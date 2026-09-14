#!/usr/bin/env python3
"""
Tasks 1/2/5: probe every extracted video with ffprobe, extract any embedded
DJI telemetry (SRT muxed as a subtitle track), and write:
  audit/metadata.csv         - one row per video
  audit/clip_scores.csv      - blank hand-scoring template
  audit/srt/<video>.srt      - recovered telemetry sidecars
  audit/telemetry_summary.csv- parsed per-clip telemetry ranges

Failures are logged and never abort the run.
"""
import csv, json, os, re, subprocess, sys, traceback
from fractions import Fraction

ROOT = "/Users/stephanienoe/Desktop/shrak"
EXTRACTED = os.path.join(ROOT, "extracted")
AUDIT = os.path.join(ROOT, "audit")
SRTDIR = os.path.join(AUDIT, "srt")
LOGDIR = os.path.join(AUDIT, "logs")
for d in (AUDIT, SRTDIR, LOGDIR):
    os.makedirs(d, exist_ok=True)

FAILLOG = os.path.join(LOGDIR, "failures.log")
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".mts"}


def log_fail(path, stage, err):
    with open(FAILLOG, "a") as fh:
        fh.write(f"[{stage}] {path}\n    {err}\n")
    print(f"    !! {stage} FAILED: {err}", flush=True)


def find_videos():
    out = []
    for dp, dn, fn in os.walk(EXTRACTED):
        dn.sort()
        for f in sorted(fn):
            if os.path.splitext(f)[1].lower() in VIDEO_EXTS:
                out.append(os.path.join(dp, f))
    return sorted(out)


def ratio(s):
    try:
        if not s or s == "0/0":
            return None
        return float(Fraction(s))
    except Exception:
        return None


def probe(path):
    cmd = ["ffprobe", "-v", "error", "-print_format", "json",
           "-show_format", "-show_streams", path]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if r.returncode != 0:
        raise RuntimeError((r.stderr or "ffprobe nonzero exit").strip()[:400])
    return json.loads(r.stdout)


def group_of(relpath):
    """Classify: raw field clip / curated / already-processed ML output."""
    p = "/" + relpath.replace("\\", "/").lstrip("/")
    if "/Tracking/" in p:
        return "tracking_output"
    if "/Good Quality/" in p:
        return "good_quality"
    return "raw"


# ---- DJI SRT parsing -------------------------------------------------------
FIELD_RE = re.compile(r"\[\s*([A-Za-z_]+)\s*:\s*([^\]]+?)\s*\]")
FRAMECNT_RE = re.compile(r"FrameCnt\s*:\s*(\d+)")
DIFFTIME_RE = re.compile(r"DiffTime\s*:\s*(\d+)ms")
DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")


def extract_srt(video, dest):
    """Pull subtitle stream 0 out to a .srt file. Returns True if written."""
    r = subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", video, "-map", "0:s:0", dest],
        capture_output=True, text=True, timeout=600)
    return r.returncode == 0 and os.path.exists(dest) and os.path.getsize(dest) > 0


def parse_srt(path):
    """Parse DJI telemetry SRT -> list of dicts."""
    with open(path, "r", errors="replace") as fh:
        text = fh.read()
    text = re.sub(r"</?font[^>]*>", "", text)
    recs = []
    for block in re.split(r"\n\s*\n", text):
        if "[" not in block:
            continue
        rec = {k.lower(): v for k, v in FIELD_RE.findall(block)}
        if not rec:
            continue
        m = FRAMECNT_RE.search(block)
        if m:
            rec["framecnt"] = m.group(1)
        m = DIFFTIME_RE.search(block)
        if m:
            rec["difftime_ms"] = m.group(1)
        m = DATE_RE.search(block)
        if m:
            rec["datetime"] = m.group(1)
        recs.append(rec)
    return recs


def fnum(v):
    try:
        return float(str(v).strip())
    except Exception:
        return None


def main():
    videos = find_videos()
    print(f"Found {len(videos)} video files under extracted/\n", flush=True)

    meta_rows, tel_rows = [], []
    failures = 0

    for i, path in enumerate(videos, 1):
        rel = os.path.relpath(path, EXTRACTED)
        archive = rel.split(os.sep)[0]
        inner = os.sep.join(rel.split(os.sep)[2:])
        base = os.path.basename(path)
        print(f"[{i}/{len(videos)}] {base}", flush=True)

        row = {
            "filename": base,
            "group": group_of(inner),
            "archive_part": archive.split("-1-")[-1],
            "rel_path": rel,
            "size_bytes": os.path.getsize(path),
            "size_mb": round(os.path.getsize(path) / 1e6, 1),
        }

        try:
            info = probe(path)
        except Exception as e:
            log_fail(path, "ffprobe", str(e))
            row.update({"probe_ok": "NO", "error": str(e)[:200]})
            meta_rows.append(row)
            failures += 1
            continue

        fmt = info.get("format", {})
        streams = info.get("streams", [])
        v = next((s for s in streams if s.get("codec_type") == "video"), None)
        subs = [s for s in streams if s.get("codec_type") == "subtitle"]
        auds = [s for s in streams if s.get("codec_type") == "audio"]

        if v is None:
            log_fail(path, "no-video-stream", "container has no video stream")
            row.update({"probe_ok": "NO", "error": "no video stream"})
            meta_rows.append(row)
            failures += 1
            continue

        dur = fnum(fmt.get("duration")) or fnum(v.get("duration"))
        fps = ratio(v.get("avg_frame_rate")) or ratio(v.get("r_frame_rate"))
        nb = v.get("nb_frames")
        try:
            frames = int(nb) if nb not in (None, "N/A") else None
        except Exception:
            frames = None
        frames_est = ""
        if frames is None and dur and fps:
            frames = int(round(dur * fps))
            frames_est = "estimated"

        br = fnum(fmt.get("bit_rate")) or fnum(v.get("bit_rate"))
        if br is None and dur:
            br = os.path.getsize(path) * 8 / dur

        row.update({
            "probe_ok": "YES",
            "duration_s": round(dur, 3) if dur else "",
            "duration_hms": (f"{int(dur//3600):02d}:{int(dur%3600//60):02d}:{dur%60:06.3f}"
                             if dur else ""),
            "width": v.get("width", ""),
            "height": v.get("height", ""),
            "resolution": f"{v.get('width')}x{v.get('height')}",
            "fps": round(fps, 3) if fps else "",
            "codec": v.get("codec_name", ""),
            "profile": v.get("profile", ""),
            "pix_fmt": v.get("pix_fmt", ""),
            "bitrate_bps": int(br) if br else "",
            "bitrate_mbps": round(br / 1e6, 2) if br else "",
            "frame_count": frames if frames is not None else "",
            "frame_count_note": frames_est,
            "n_audio_streams": len(auds),
            "n_subtitle_streams": len(subs),
            "has_telemetry": "",
            "encoder": fmt.get("tags", {}).get("encoder", ""),
            "creation_time": fmt.get("tags", {}).get("creation_time", ""),
            "error": "",
        })

        # ---- telemetry recovery ----
        if subs:
            srt_path = os.path.join(SRTDIR, os.path.splitext(base)[0] + ".srt")
            try:
                if extract_srt(path, srt_path):
                    recs = parse_srt(srt_path)
                    if recs:
                        row["has_telemetry"] = "YES"
                        alts = [fnum(r.get("altitude")) for r in recs]
                        alts = [a for a in alts if a is not None]
                        lats = [fnum(r.get("latitude")) for r in recs]
                        lats = [a for a in lats if a is not None and a != 0]
                        lons = [fnum(r.get("longtitude") or r.get("longitude")) for r in recs]
                        lons = [a for a in lons if a is not None and a != 0]
                        fl = [fnum(r.get("focal_len")) for r in recs]
                        fl = [a for a in fl if a is not None]
                        tel_rows.append({
                            "filename": base,
                            "group": row["group"],
                            "n_records": len(recs),
                            "fields_present": "|".join(sorted(set(
                                k for r in recs for k in r.keys()))),
                            "datetime_first": recs[0].get("datetime", ""),
                            "datetime_last": recs[-1].get("datetime", ""),
                            "framecnt_first": recs[0].get("framecnt", ""),
                            "framecnt_last": recs[-1].get("framecnt", ""),
                            "alt_min_m": round(min(alts), 2) if alts else "",
                            "alt_max_m": round(max(alts), 2) if alts else "",
                            "alt_mean_m": round(sum(alts) / len(alts), 2) if alts else "",
                            "lat_mean": round(sum(lats) / len(lats), 6) if lats else "",
                            "lon_mean": round(sum(lons) / len(lons), 6) if lons else "",
                            "focal_len_mm": (round(sum(fl) / len(fl) / 10, 1) if fl else ""),
                            "gsd_cm_per_px_mean": "",
                            "shark_px_per_metre": "",
                            "iso_first": recs[0].get("iso", ""),
                            "shutter_first": recs[0].get("shutter", ""),
                            "fnum_first": recs[0].get("fnum", ""),
                        })
                        # DJI focal_len is 35mm-equivalent -> pair with 36mm ref width
                        try:
                            _alt = sum(alts) / len(alts)
                            _fl = (sum(fl) / len(fl)) / 10.0
                            _g = 36.0 * _alt / (_fl * int(row["width"])) * 100.0
                            tel_rows[-1]["gsd_cm_per_px_mean"] = round(_g, 3)
                            tel_rows[-1]["shark_px_per_metre"] = round(100.0 / _g, 1)
                        except Exception:
                            pass
                        print(f"    telemetry: {len(recs)} records, "
                              f"alt {min(alts) if alts else '?'}-{max(alts) if alts else '?'} m",
                              flush=True)
                    else:
                        row["has_telemetry"] = "EMPTY"
                        print("    subtitle track present but no telemetry fields", flush=True)
                else:
                    row["has_telemetry"] = "EXTRACT_FAILED"
                    log_fail(path, "srt-extract", "ffmpeg could not demux subtitle")
            except Exception as e:
                row["has_telemetry"] = "ERROR"
                log_fail(path, "srt-parse", traceback.format_exc(limit=1))
        else:
            row["has_telemetry"] = "NO"

        meta_rows.append(row)

    # ---- write metadata.csv ----
    cols = ["filename", "group", "archive_part", "duration_s", "duration_hms",
            "resolution", "width", "height", "fps", "codec", "profile", "pix_fmt",
            "bitrate_bps", "bitrate_mbps", "frame_count", "frame_count_note",
            "size_bytes", "size_mb", "has_telemetry", "n_subtitle_streams",
            "n_audio_streams", "encoder", "creation_time", "probe_ok",
            "rel_path", "error"]
    with open(os.path.join(AUDIT, "metadata.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in meta_rows:
            w.writerow(r)

    # ---- telemetry summary ----
    if tel_rows:
        with open(os.path.join(AUDIT, "telemetry_summary.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(tel_rows[0].keys()))
            w.writeheader()
            w.writerows(tel_rows)

    # ---- Task 5: blank scoring template ----
    score_cols = ["filename", "water_clarity", "glare", "sea_state", "n_sharks",
                  "n_watercraft", "submersion_freq", "shark_len_px",
                  "frame_width_px", "drone_motion", "notes"]
    with open(os.path.join(AUDIT, "clip_scores.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(score_cols)
        for r in meta_rows:
            w.writerow([r["filename"], "", "", "", "", "", "", "",
                        r.get("width", ""), "", ""])

    print(f"\nWrote audit/metadata.csv ({len(meta_rows)} rows)")
    print(f"Wrote audit/clip_scores.csv ({len(meta_rows)} rows)")
    print(f"Wrote audit/telemetry_summary.csv ({len(tel_rows)} rows)")
    print(f"Failures: {failures} (see audit/logs/failures.log)" if failures
          else "Failures: 0")


if __name__ == "__main__":
    main()
