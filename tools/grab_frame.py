#!/usr/bin/env python3
"""
grab_frame.py - save one frame at FULL native resolution, no downscaling.

Built for hand-measuring shark length in pixels, so fidelity is the point:
output is lossless PNG at the video's native WxH with no scaling filter and
no re-encode quality loss.

Usage
-----
  python3 tools/grab_frame.py VIDEO --time 00:01:23.5
  python3 tools/grab_frame.py VIDEO --time 83.5
  python3 tools/grab_frame.py VIDEO --frame 2504
  python3 tools/grab_frame.py VIDEO --frame 2504 --exact      # decode-exact
  python3 tools/grab_frame.py VIDEO --time 83.5 --outdir some/dir
  python3 tools/grab_frame.py VIDEO --time 83.5 --jpg         # if you need small

VIDEO may be a full path, or just a filename -- it will be located under
extracted/ automatically.

If the clip carries DJI telemetry (audit/srt/<name>.srt), the altitude and
focal length at that frame are printed along with the ground-sample-distance
in cm/pixel, so a pixel measurement converts straight to metres.
"""
import argparse, json, os, re, subprocess, sys
from fractions import Fraction

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXTRACTED = os.path.join(ROOT, "extracted")
FRAMES = os.path.join(ROOT, "audit", "frames")
SRTDIR = os.path.join(ROOT, "audit", "srt")

# DJI SRT reports focal_len as the 35mm-EQUIVALENT focal length (280 = 28.0 mm),
# so it must be paired with the 35mm full-frame reference width of 36 mm -- NOT
# the drone's physical sensor width. Verified empirically against this dataset:
# a surfboard in 20210910_SharkInsideLineUp at 59.95 m measures 137 px, giving
# 2.76 m with this model (correct for a longboard/SUP) vs 1.01 m if the physical
# sensor width were used. Override with --ref-width only if you re-derive it.
REF_WIDTH_35MM = 36.0


def die(msg, code=1):
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(code)


def resolve_video(arg):
    if os.path.isfile(arg):
        return os.path.abspath(arg)
    hits = []
    for dp, dn, fn in os.walk(EXTRACTED):
        for f in fn:
            if f == arg or os.path.splitext(f)[0] == arg:
                hits.append(os.path.join(dp, f))
    if not hits:
        die(f"video not found: {arg}")
    if len(hits) > 1:
        print("warning: multiple matches, using the first:", file=sys.stderr)
        for h in hits:
            print(f"   {h}", file=sys.stderr)
    return hits[0]


def parse_time(s):
    """'83.5' | '1:23.5' | '00:01:23.5' -> seconds (float)."""
    s = str(s).strip()
    if re.fullmatch(r"[0-9]*\.?[0-9]+", s):
        return float(s)
    parts = s.split(":")
    if not 2 <= len(parts) <= 3:
        die(f"unparseable timestamp: {s}")
    parts = [float(p) for p in parts]
    while len(parts) < 3:
        parts.insert(0, 0.0)
    h, m, sec = parts
    return h * 3600 + m * 60 + sec


def fmt_ts(sec):
    h = int(sec // 3600); m = int(sec % 3600 // 60); s = sec % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}"


def probe(path):
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json",
         "-show_format", "-show_streams", path],
        capture_output=True, text=True)
    if r.returncode != 0:
        die(f"ffprobe failed: {r.stderr.strip()[:300]}")
    info = json.loads(r.stdout)
    v = next((s for s in info["streams"] if s.get("codec_type") == "video"), None)
    if v is None:
        die("no video stream in file")
    fps = None
    for key in ("avg_frame_rate", "r_frame_rate"):
        try:
            f = float(Fraction(v.get(key, "0/0")))
            if f > 0:
                fps = f
                break
        except Exception:
            pass
    dur = None
    for src in (info.get("format", {}).get("duration"), v.get("duration")):
        try:
            dur = float(src)
            break
        except Exception:
            pass
    return {"w": v.get("width"), "h": v.get("height"), "fps": fps, "dur": dur}


# ---------- telemetry lookup ----------
FIELD_RE = re.compile(r"\[\s*([A-Za-z_]+)\s*:\s*([^\]]+?)\s*\]")
FRAMECNT_RE = re.compile(r"FrameCnt\s*:\s*(\d+)")


def telemetry_at(video, frame_idx):
    srt = os.path.join(SRTDIR, os.path.splitext(os.path.basename(video))[0] + ".srt")
    if not os.path.isfile(srt):
        return None
    try:
        text = re.sub(r"</?font[^>]*>", "", open(srt, errors="replace").read())
    except Exception:
        return None
    blocks = [b for b in re.split(r"\n\s*\n", text) if "[" in b]
    if not blocks:
        return None
    idx = min(max(frame_idx, 0), len(blocks) - 1)
    rec = {k.lower(): v for k, v in FIELD_RE.findall(blocks[idx])}
    m = FRAMECNT_RE.search(blocks[idx])
    if m:
        rec["framecnt"] = m.group(1)
    return rec or None


def main():
    ap = argparse.ArgumentParser(
        description="Save one frame at full native resolution (no downscaling).")
    ap.add_argument("video", help="path, or bare filename to find under extracted/")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--time", "-t", help="timestamp: SS.s, MM:SS.s or HH:MM:SS.s")
    g.add_argument("--frame", "-f", type=int, help="zero-based frame number")
    ap.add_argument("--outdir", default=FRAMES, help=f"default: {FRAMES}")
    ap.add_argument("--exact", action="store_true",
                    help="decode sequentially for guaranteed frame-exactness "
                         "(slow on long clips; default seek is already "
                         "frame-accurate for these h264 files)")
    ap.add_argument("--jpg", action="store_true",
                    help="write JPEG q=1 instead of lossless PNG (smaller, "
                         "NOT recommended for pixel measurement)")
    ap.add_argument("--ref-width", type=float, default=REF_WIDTH_35MM,
                    help="35mm-equivalent reference sensor width in mm for GSD "
                         f"math (default {REF_WIDTH_35MM}; DJI focal_len is a "
                         "35mm-equivalent value)")
    ap.add_argument("--quiet", "-q", action="store_true")
    a = ap.parse_args()

    video = resolve_video(a.video)
    meta = probe(video)
    fps, dur = meta["fps"], meta["dur"]

    if a.frame is not None:
        if fps is None:
            die("cannot convert frame number without a frame rate")
        frame_idx = a.frame
        t = frame_idx / fps
    else:
        t = parse_time(a.time)
        frame_idx = int(round(t * fps)) if fps else -1

    if dur is not None and t > dur + 0.5:
        die(f"requested {fmt_ts(t)} is past end of clip ({fmt_ts(dur)})")
    if t < 0:
        die("negative timestamp")

    os.makedirs(a.outdir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(video))[0]
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("_")
    ext = "jpg" if a.jpg else "png"
    ts_tag = fmt_ts(t).replace(":", "-").replace(".", "p")
    out = os.path.join(a.outdir, f"{safe}_f{frame_idx:06d}_t{ts_tag}.{ext}")

    # No -vf scale anywhere: the frame lands at native resolution.
    if a.exact and a.frame is not None:
        cmd = ["ffmpeg", "-v", "error", "-y", "-i", video,
               "-vf", f"select=eq(n\\,{frame_idx})", "-fps_mode", "passthrough",
               "-frames:v", "1"]
    else:
        # input seek: fast, and frame-accurate (ffmpeg decodes from the
        # preceding keyframe up to the requested pts)
        cmd = ["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.6f}", "-i", video,
               "-frames:v", "1"]
    if a.jpg:
        cmd += ["-q:v", "1"]
    else:
        cmd += ["-compression_level", "3"]
    cmd += [out]

    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(out):
        die(f"ffmpeg failed: {(r.stderr or '').strip()[:400]}")

    if a.quiet:
        print(out)
        return

    # verify we really got native resolution
    got = probe(out)
    native_ok = (got["w"], got["h"]) == (meta["w"], meta["h"])
    print(f"saved   {out}")
    print(f"source  {os.path.basename(video)}")
    print(f"time    {fmt_ts(t)}   frame {frame_idx}"
          + (f"   (fps {fps:.3f})" if fps else ""))
    print(f"size    {got['w']}x{got['h']}  "
          f"{'== native, no downscaling' if native_ok else '!! MISMATCH vs native '
             + str(meta['w']) + 'x' + str(meta['h'])}"
          f"   [{os.path.getsize(out)/1e6:.2f} MB {ext.upper()}]")

    tel = telemetry_at(video, frame_idx)
    if tel:
        alt = tel.get("altitude")
        fl = tel.get("focal_len")
        print(f"telem   alt {alt} m   focal_len {fl} (= {float(fl)/10:.1f} mm)"
              if fl else f"telem   alt {alt} m")
        lat, lon = tel.get("latitude"), tel.get("longtitude") or tel.get("longitude")
        if lat and lon:
            print(f"        lat {lat}  lon {lon}")
        try:
            alt_m = float(alt); fl_mm = float(fl) / 10.0
            gsd_cm = (a.ref_width * alt_m) / (fl_mm * meta["w"]) * 100.0
            print(f"        GSD ~{gsd_cm:.3f} cm/px"
                  f"   ({a.ref_width}mm ref / {fl_mm:.1f}mm equiv / {meta['w']}px)")
            print(f"        -> N px  =  N x {gsd_cm/100:.5f} m"
                  f"   (e.g. 200 px = {200*gsd_cm/100:.2f} m)")
            print("        caveats: assumes nadir view, and DJI altitude is "
                  "relative to the\n                 takeoff point -- if launched "
                  "from a bluff, true height above\n                 water is "
                  "greater and real sizes scale up with it.")
        except Exception:
            pass
    else:
        print("telem   (no SRT found for this clip in audit/srt/)")


if __name__ == "__main__":
    main()
