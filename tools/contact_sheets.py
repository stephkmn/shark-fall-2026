#!/usr/bin/env python3
"""
Task 3: build one labeled contact sheet PNG per video.

Samples N frames at even intervals across the clip, downscales each to a
readable tile, and tiles them with a per-tile label showing the timestamp
and frame number (so you can seek straight to it in VLC) plus the drone
altitude at that moment when telemetry is available.

  python3 tools/contact_sheets.py                 # all videos
  python3 tools/contact_sheets.py --frames 12 --tile-width 480
  python3 tools/contact_sheets.py --only SharkSUP # substring filter
  python3 tools/contact_sheets.py --force         # redo existing sheets

A video that fails to open is logged to audit/logs/failures.log and skipped;
the run continues.
"""
import argparse, csv, json, os, re, subprocess, sys, traceback
from fractions import Fraction
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXTRACTED = os.path.join(ROOT, "extracted")
AUDIT = os.path.join(ROOT, "audit")
SHEETS = os.path.join(AUDIT, "contact_sheets")
SRTDIR = os.path.join(AUDIT, "srt")
LOGDIR = os.path.join(AUDIT, "logs")
TMP = os.path.join(LOGDIR, ".tiles_tmp")
FAILLOG = os.path.join(LOGDIR, "failures.log")
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".mts"}

FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Monaco.ttf",
    "/Library/Fonts/Arial.ttf",
]


def font(size):
    for p in FONT_CANDIDATES:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def log_fail(path, stage, err):
    os.makedirs(LOGDIR, exist_ok=True)
    with open(FAILLOG, "a") as fh:
        fh.write(f"[{stage}] {path}\n    {err}\n")
    print(f"    !! {stage}: {err}", flush=True)


def fmt_ts(sec):
    h = int(sec // 3600); m = int(sec % 3600 // 60); s = sec % 60
    return (f"{h:d}:{m:02d}:{s:06.3f}" if h else f"{m:02d}:{s:06.3f}")


def probe(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json",
                        "-show_format", "-show_streams", path],
                       capture_output=True, text=True, timeout=180)
    if r.returncode != 0:
        raise RuntimeError((r.stderr or "ffprobe failed").strip()[:300])
    info = json.loads(r.stdout)
    v = next((s for s in info["streams"] if s.get("codec_type") == "video"), None)
    if v is None:
        raise RuntimeError("no video stream")
    fps = None
    for k in ("avg_frame_rate", "r_frame_rate"):
        try:
            f = float(Fraction(v.get(k, "0/0")))
            if f > 0:
                fps = f; break
        except Exception:
            pass
    dur = None
    for src in (info.get("format", {}).get("duration"), v.get("duration")):
        try:
            dur = float(src); break
        except Exception:
            pass
    if not dur or dur <= 0:
        raise RuntimeError("could not determine duration")
    return {"w": v.get("width"), "h": v.get("height"), "fps": fps, "dur": dur,
            "codec": v.get("codec_name", "?")}


FIELD_RE = re.compile(r"\[\s*([A-Za-z_]+)\s*:\s*([^\]]+?)\s*\]")


def load_telemetry(video):
    srt = os.path.join(SRTDIR, os.path.splitext(os.path.basename(video))[0] + ".srt")
    if not os.path.isfile(srt):
        return None
    try:
        text = re.sub(r"</?font[^>]*>", "", open(srt, errors="replace").read())
        blocks = [b for b in re.split(r"\n\s*\n", text) if "[" in b]
        return [{k.lower(): v for k, v in FIELD_RE.findall(b)} for b in blocks] or None
    except Exception:
        return None


def grab_tile(video, t, width, dest):
    """One downscaled frame at time t. Tiles are for review only, so scaling
    here is fine -- full-res grabs are what tools/grab_frame.py is for."""
    r = subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.6f}", "-i", video,
         "-frames:v", "1", "-vf", f"scale={width}:-2:flags=lanczos",
         "-q:v", "2", dest],
        capture_output=True, text=True, timeout=300)
    return r.returncode == 0 and os.path.exists(dest) and os.path.getsize(dest) > 0


def build_sheet(video, args, meta_lookup):
    base = os.path.basename(video)
    stem = os.path.splitext(base)[0]
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("_")
    out = os.path.join(SHEETS, safe + ".png")
    if os.path.exists(out) and not args.force:
        print("    (exists, skipping)", flush=True)
        return "skipped"

    m = probe(video)
    dur, fps = m["dur"], m["fps"]
    n = args.frames
    # centre of each of n equal slices -> never lands on a black first/last frame
    times = [dur * (i + 0.5) / n for i in range(n)]
    tel = load_telemetry(video)

    os.makedirs(TMP, exist_ok=True)
    tiles = []
    for i, t in enumerate(times):
        tp = os.path.join(TMP, f"t{i:03d}.jpg")
        if grab_tile(video, t, args.tile_width, tp):
            fr = int(round(t * fps)) if fps else -1
            alt = ""
            if tel:
                rec = tel[min(int(round(t * fps)) if fps else 0, len(tel) - 1)]
                a = rec.get("altitude")
                if a:
                    try:
                        alt = f"  alt {float(a):.1f}m"
                    except Exception:
                        alt = f"  alt {a}"
            tiles.append((tp, t, fr, alt))
        else:
            log_fail(video, "frame-grab", f"no frame at {fmt_ts(t)}")

    if not tiles:
        raise RuntimeError("no frames could be extracted")

    tw, th = Image.open(tiles[0][0]).size
    cols = args.cols
    rows = (len(tiles) + cols - 1) // cols
    lab_h = max(20, int(tw * 0.055))
    pad, hdr = 6, 78
    W = cols * tw + pad * (cols + 1)
    H = hdr + rows * (th + lab_h + pad) + pad

    sheet = Image.new("RGB", (W, H), (22, 24, 28))
    d = ImageDraw.Draw(sheet)
    f_title = font(23)
    f_meta = font(15)
    f_lab = font(max(12, int(tw * 0.036)))

    grp = meta_lookup.get(base, {}).get("group", "")
    warn = "   [PROCESSED ML OUTPUT - not raw footage]" if grp == "tracking_output" else ""
    d.text((pad + 4, 8), base, fill=(240, 240, 245), font=f_title)
    info = (f"{m['w']}x{m['h']}  {fps:.2f} fps  {fmt_ts(dur)}  {m['codec']}  "
            f"{len(tiles)} samples  group={grp or '?'}"
            f"{'  telemetry=YES' if tel else '  telemetry=NO'}")
    d.text((pad + 4, 40), info + warn, fill=(150, 200, 160) if not warn
           else (235, 170, 90), font=f_meta)
    d.line([(0, hdr - 5), (W, hdr - 5)], fill=(60, 64, 72), width=1)

    for i, (tp, t, fr, alt) in enumerate(tiles):
        r_, c_ = divmod(i, cols)
        x = pad + c_ * (tw + pad)
        y = hdr + r_ * (th + lab_h + pad)
        try:
            sheet.paste(Image.open(tp).convert("RGB"), (x, y))
        except Exception as e:
            log_fail(video, "tile-paste", str(e))
            continue
        d.rectangle([x, y + th, x + tw - 1, y + th + lab_h - 1], fill=(38, 41, 47))
        d.text((x + 5, y + th + max(2, (lab_h - f_lab.size) // 2 - 1)),
               f"{fmt_ts(t)}   f{fr}{alt}", fill=(225, 228, 235), font=f_lab)

    os.makedirs(SHEETS, exist_ok=True)
    sheet.save(out, "PNG", optimize=True)
    for tp, *_ in tiles:
        try:
            os.remove(tp)
        except OSError:
            pass
    print(f"    -> {os.path.relpath(out, ROOT)}  "
          f"({W}x{H}, {os.path.getsize(out)/1e6:.1f} MB)", flush=True)
    return "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--tile-width", type=int, default=480)
    ap.add_argument("--only", default=None, help="substring filter on filename")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    meta_lookup = {}
    mp = os.path.join(AUDIT, "metadata.csv")
    if os.path.exists(mp):
        meta_lookup = {r["filename"]: r for r in csv.DictReader(open(mp))}

    vids = []
    for dp, dn, fn in os.walk(EXTRACTED):
        dn.sort()
        for f in sorted(fn):
            if os.path.splitext(f)[1].lower() in VIDEO_EXTS:
                if args.only and args.only.lower() not in f.lower():
                    continue
                vids.append(os.path.join(dp, f))
    vids.sort()

    os.makedirs(SHEETS, exist_ok=True)
    counts = {"ok": 0, "skipped": 0, "failed": 0}
    for i, v in enumerate(vids, 1):
        print(f"[{i}/{len(vids)}] {os.path.basename(v)}", flush=True)
        try:
            counts[build_sheet(v, args, meta_lookup)] += 1
        except Exception as e:
            log_fail(v, "contact-sheet", traceback.format_exc(limit=2))
            counts["failed"] += 1
    print(f"\ncontact sheets: {counts['ok']} built, {counts['skipped']} skipped, "
          f"{counts['failed']} failed -> {os.path.relpath(SHEETS, ROOT)}/")


if __name__ == "__main__":
    main()
