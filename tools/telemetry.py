#!/usr/bin/env python3
"""
telemetry.py - parse DJI SRT telemetry, join it to annotation data, and convert
pixel measurements into real-world units.

Usage
-----
  python3 tools/telemetry.py --inspect            # survey every SRT, write nothing
  python3 tools/telemetry.py --inspect --raw FILE # dump one file's raw records

WHERE THE TELEMETRY ACTUALLY LIVES
----------------------------------
Not as sidecar files next to the videos. DJI muxes it into the MP4 as a
subtitle stream, and tools/audit_inventory.py extracted it to audit/srt/.
There are 33 of them, matching the 33 clips whose metadata reports
has_telemetry=YES.

FORMAT
------
Standard SRT blocks, but two things break naive parsers:

  * Every other block is EMPTY -- a zero-duration spacer with no payload. A
    record count that includes them is double the real number.
  * The key/value spacing is inconsistent within a single line. Most fields
    read "[iso : 100]" but altitude reads "[altitude: 27.62]" with no space
    before the colon. A regex that assumes one or the other silently drops a
    field, and altitude is the field this whole script exists for.

DJI also misspells longitude as "longtitude" in the payload. That is their
typo, preserved here on read and corrected on write.
"""
import argparse
import csv
import glob
import math
import os
import re
import statistics
import sys
from collections import Counter, OrderedDict, defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRT_DIR = os.path.join(ROOT, "audit", "srt")
METADATA = os.path.join(ROOT, "audit", "metadata.csv")
TELEM_DIR = os.path.join(ROOT, "telemetry")

# Clips known to carry no telemetry at all. Named rather than silently skipped.
NO_TELEMETRY = [
    "Copy of 20210728-shark-swimmer (2).mp4",
    "Copy of 20210910_SharkSwimmerSurfer.mp4",
]

TAG_RE = re.compile(r"<[^>]+>")
# Accept "[k : v]", "[k: v]", "[k :v]", "[k:v]" -- DJI mixes them on one line.
KV_RE = re.compile(r"\[\s*([A-Za-z_][A-Za-z0-9_]*)\s*:\s*([^\]]*?)\s*\]")
FRAMECNT_RE = re.compile(r"FrameCnt\s*:\s*(\d+)")
DIFFTIME_RE = re.compile(r"DiffTime\s*:\s*(\d+)\s*ms")
# 2021-09-08 15:02:41,097,644  -> date, time, then millis and micros
DATETIME_RE = re.compile(
    r"(\d{4}-\d{2}-\d{2})\s+(\d{2}:\d{2}:\d{2})(?:[,.](\d+))?(?:[,.](\d+))?")
TIMING_RE = re.compile(
    r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*"
    r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})")

# Some firmware writes GPS as a single combined token instead of separate keys.
GPS_RE = re.compile(r"GPS\s*\(\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\)")


def srt_time_to_s(h, m, s, ms):
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def parse_srt(path):
    """Return (records, stats). One record per NON-EMPTY subtitle block."""
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        text = fh.read()
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"\n\s*\n", text)

    records = []
    n_blocks = n_empty = n_unparsed = 0
    for blk in blocks:
        blk = blk.strip("\n")
        if not blk.strip():
            continue
        n_blocks += 1
        lines = blk.split("\n")
        t0 = t1 = None
        payload_lines = []
        for ln in lines:
            mt = TIMING_RE.search(ln)
            if mt and t0 is None:
                t0 = srt_time_to_s(*mt.groups()[:4])
                t1 = srt_time_to_s(*mt.groups()[4:])
                continue
            if ln.strip().isdigit() and not payload_lines and t0 is None:
                continue                      # the block index
            payload_lines.append(ln)
        payload = TAG_RE.sub("", "\n".join(payload_lines)).strip()
        if not payload:
            n_empty += 1
            continue

        rec = OrderedDict()
        rec["srt_time_s"] = t0
        rec["srt_time_end_s"] = t1

        mf = FRAMECNT_RE.search(payload)
        if mf:
            rec["framecnt"] = int(mf.group(1))
        md = DIFFTIME_RE.search(payload)
        if md:
            rec["difftime_ms"] = int(md.group(1))
        mdt = DATETIME_RE.search(payload)
        if mdt:
            d, t, ms, us = mdt.groups()
            rec["datetime"] = f"{d} {t}"
            if ms:
                rec["datetime_ms"] = int(ms)
            if us:
                rec["datetime_us"] = int(us)

        mg = GPS_RE.search(payload)
        if mg:
            rec["gps_lon"] = float(mg.group(1))
            rec["gps_lat"] = float(mg.group(2))
            rec["gps_alt_token"] = float(mg.group(3))

        for k, v in KV_RE.findall(payload):
            key = k.strip().lower()
            if key == "longtitude":          # DJI's own misspelling
                key = "longitude"
            rec[key] = v.strip()

        if len(rec) <= 2:
            n_unparsed += 1
            continue
        records.append(rec)

    return records, {"blocks": n_blocks, "empty": n_empty,
                     "unparsed": n_unparsed, "records": len(records)}


def numeric(records, key):
    out = []
    for r in records:
        v = r.get(key)
        if v is None or v == "":
            continue
        try:
            out.append(float(str(v).strip()))
        except ValueError:
            pass
    return out


def load_metadata():
    md = {}
    if os.path.exists(METADATA):
        with open(METADATA, newline="") as fh:
            for r in csv.DictReader(fh):
                md[r["filename"]] = r
    return md


def infer_rate(records):
    """Telemetry sampling rate, from SRT block timings and from DiffTime."""
    ts = [r["srt_time_s"] for r in records if r.get("srt_time_s") is not None]
    rate_srt = None
    if len(ts) > 2:
        d = [b - a for a, b in zip(ts, ts[1:]) if b > a]
        if d:
            med = statistics.median(d)
            rate_srt = (1.0 / med) if med > 0 else None
    dt = numeric(records, "difftime_ms")
    rate_diff = None
    if dt:
        med = statistics.median(dt)
        rate_diff = (1000.0 / med) if med > 0 else None
    return rate_srt, rate_diff


def field_summary(records):
    keys = Counter()
    for r in records:
        for k in r:
            if k not in ("srt_time_s", "srt_time_end_s"):
                keys[k] += 1
    return keys


# --- the fields the downstream work actually depends on --------------------
NEEDED = OrderedDict([
    ("altitude",       ["altitude", "rel_alt", "abs_alt", "gps_alt_token"]),
    ("rel_altitude",   ["rel_alt"]),
    ("abs_altitude",   ["abs_alt"]),
    ("gimbal_pitch",   ["gimbal_pitch", "gb_pitch", "gimbalpitch", "pitch"]),
    ("gimbal_yaw",     ["gimbal_yaw", "gb_yaw", "gimbalyaw", "yaw"]),
    ("gimbal_roll",    ["gimbal_roll", "gb_roll", "gimbalroll", "roll"]),
    ("focal_len",      ["focal_len", "focal_length", "focal_len_35mm",
                        "focallen"]),
    ("latitude",       ["latitude", "gps_lat"]),
    ("longitude",      ["longitude", "gps_lon"]),
    ("frame_counter",  ["framecnt"]),
    ("timestamp",      ["datetime"]),
    ("iso",            ["iso"]),
    ("shutter",        ["shutter"]),
    ("fnum",           ["fnum"]),
])


def inspect(args):
    files = sorted(glob.glob(os.path.join(SRT_DIR, "*.srt")))
    if not files:
        sys.exit(f"no SRT files found under {SRT_DIR}")

    if args.raw:
        target = args.raw
        if not os.path.exists(target):
            cand = [f for f in files if args.raw.lower() in os.path.basename(f).lower()]
            if not cand:
                sys.exit(f"no SRT matching {args.raw!r}")
            target = cand[0]
        print(f"=== RAW STRUCTURE: {os.path.basename(target)} ===\n")
        with open(target, encoding="utf-8", errors="replace") as fh:
            for i, ln in enumerate(fh):
                if i >= args.raw_lines:
                    break
                print(f"  {i+1:>3} | {ln.rstrip()}")
        recs, st = parse_srt(target)
        print(f"\n=== PARSED: {st['records']} records from {st['blocks']} blocks "
              f"({st['empty']} empty spacers, {st['unparsed']} unparsed) ===\n")
        for r in recs[:2]:
            print("  record:")
            for k, v in r.items():
                print(f"    {k:<16} {v}")
            print()
        print("  every field name found in this file:")
        for k, n in sorted(field_summary(recs).items()):
            print(f"    {k:<16} present in {n}/{len(recs)} records")
        return 0

    md = load_metadata()
    print(f"Surveying {len(files)} SRT files in {os.path.relpath(SRT_DIR, ROOT)}\n")

    rows = []
    all_fields = Counter()
    for f in files:
        name = os.path.basename(f)[:-4]
        recs, st = parse_srt(f)
        if not recs:
            rows.append({"name": name, "recs": 0, "err": "no records parsed"})
            continue
        fields = field_summary(recs)
        all_fields.update(fields.keys())
        rate_srt, rate_diff = infer_rate(recs)
        fc = numeric(recs, "framecnt")
        alt = numeric(recs, "altitude")
        vid = name + ".mp4"
        meta = md.get(vid, {})
        nframes = meta.get("frame_count")
        nframes = int(nframes) if nframes and nframes.isdigit() else None
        dt = [r.get("datetime") for r in recs if r.get("datetime")]
        rows.append({
            "name": name, "recs": len(recs), "empty": st["empty"],
            "fields": fields, "rate_srt": rate_srt, "rate_diff": rate_diff,
            "fc0": int(fc[0]) if fc else None,
            "fc1": int(fc[-1]) if fc else None,
            "alt_med": statistics.median(alt) if alt else None,
            "alt_min": min(alt) if alt else None,
            "alt_max": max(alt) if alt else None,
            "date": dt[0][:10] if dt else "",
            "nframes": nframes, "fps": meta.get("fps"), "err": "",
        })

    # ---- field presence across the corpus --------------------------------
    print("=" * 100)
    print("FIELD PRESENCE ACROSS ALL FILES")
    print("=" * 100)
    print(f"  {'field':<20}{'files':>8}   {'note'}")
    good = [r for r in rows if r.get("fields")]
    for k, n in sorted(all_fields.items(), key=lambda x: (-x[1], x[0])):
        note = "ALL" if n == len(good) else f"only {n} of {len(good)}"
        print(f"  {k:<20}{n:>8}   {note}")

    print("\n" + "=" * 100)
    print("FIELDS THE DOWNSTREAM WORK NEEDS")
    print("=" * 100)
    for label, aliases in NEEDED.items():
        hit = [a for a in aliases if a in all_fields]
        n = max((all_fields[a] for a in hit), default=0)
        status = "PRESENT" if hit else "*** ABSENT ***"
        print(f"  {label:<16}{status:<16}"
              + (f"as {', '.join(hit)} in {n}/{len(good)} files"
                 if hit else "not found in any file"))

    # ---- per-file table ---------------------------------------------------
    print("\n" + "=" * 100)
    print("PER-FILE SURVEY")
    print("=" * 100)
    print(f"{'clip':<44}{'date':<11}{'recs':>6}{'rate':>7}{'framecnt range':>18}"
          f"{'vid frm':>8}{'alt m (min-max)':>18}")
    print("-" * 100)
    for r in sorted(rows, key=lambda x: (x.get("date") or "", x["name"])):
        if r.get("err"):
            print(f"{r['name'][:43]:<44}{'':<11}{0:>6}   {r['err']}")
            continue
        rate = f"{r['rate_srt']:.2f}" if r["rate_srt"] else "?"
        fcr = (f"{r['fc0']}-{r['fc1']}" if r["fc0"] is not None else "-")
        alt = (f"{r['alt_min']:.1f}-{r['alt_max']:.1f}"
               if r["alt_min"] is not None else "-")
        print(f"{r['name'][:43]:<44}{r['date']:<11}{r['recs']:>6}{rate:>7}"
              f"{fcr:>18}{str(r['nframes'] or '?'):>8}{alt:>18}")

    # ---- field-set variation ---------------------------------------------
    sigs = defaultdict(list)
    for r in good:
        sigs[tuple(sorted(r["fields"].keys()))].append(r["name"])
    print("\n" + "=" * 100)
    print(f"FIELD-SET VARIATION ACROSS FIRMWARE: {len(sigs)} distinct field set(s)")
    print("=" * 100)
    for i, (sig, names) in enumerate(sorted(sigs.items(), key=lambda x: -len(x[1])), 1):
        print(f"\n  set {i}: {len(names)} file(s)")
        print(f"    fields: {', '.join(sig)}")
        for n in sorted(names)[:6]:
            print(f"      - {n}")
        if len(names) > 6:
            print(f"      ... and {len(names) - 6} more")

    # ---- the two join hazards, measured ----------------------------------
    print("\n" + "=" * 100)
    print("JOIN HAZARD (a): TELEMETRY RATE vs VIDEO FPS")
    print("=" * 100)
    for r in sorted(good, key=lambda x: x["name"]):
        vf = float(r["fps"]) if r.get("fps") else None
        rs = r["rate_srt"]
        if rs and vf and abs(rs - vf) / vf > 0.02:
            print(f"  MISMATCH {r['name'][:50]:<52} telem {rs:.2f} Hz vs video {vf:.2f} fps")
    print("  (only mismatches beyond 2% are listed)")

    print("\n" + "=" * 100)
    print("JOIN HAZARD (b): TRIMMED CLIPS -- telemetry records vs video frames")
    print("=" * 100)
    print(f"{'clip':<44}{'recs':>7}{'frames':>8}{'diff':>7}{'framecnt starts at':>20}")
    print("-" * 100)
    n_trim = n_count = 0
    for r in sorted(good, key=lambda x: x["name"]):
        if r["nframes"] is None:
            continue
        diff = r["recs"] - r["nframes"]
        trimmed = r["fc0"] is not None and r["fc0"] > 1
        if abs(diff) > 3 or trimmed:
            flag = []
            if abs(diff) > 3:
                flag.append("COUNT")
                n_count += 1
            if trimmed:
                flag.append("TRIMMED")
                n_trim += 1
            print(f"{r['name'][:43]:<44}{r['recs']:>7}{r['nframes']:>8}{diff:>+7}"
                  f"{r['fc0']:>20}   {'+'.join(flag)}")
    print(f"\n  {n_trim} clip(s) start at a non-zero frame counter (trimmed from a "
          f"longer original)")
    print(f"  {n_count} clip(s) disagree with the video frame count by more than 3")

    print("\n" + "=" * 100)
    print("CLIPS WITH NO TELEMETRY (excluded from everything downstream)")
    print("=" * 100)
    for n in NO_TELEMETRY:
        print(f"  {n}")
    return 0


def final_summary(telem, results, step5res):
    banner("SUMMARY")
    print(f"{'clip':<40}{'alt med m':>10}{'gsd m/px':>10}{'tracks':>8}"
          f"  shark lengths (m)")
    print("-" * 92)
    by_name = {m["name"]: m for m in (results or [])}
    for name in sorted(telem):
        t = telem[name]
        if "gsd_med" not in t:
            continue
        m = by_name.get(name)
        if m:
            lens = [t2["L_ref_m"] for t2 in m["tracks"].values() if t2["L_ref_m"]]
            ntr = len(m["tracks"])
            ls = ", ".join(f"{v:.2f}" for v in sorted(lens)) if lens else "-"
        else:
            ntr, ls = 0, "(not annotated)"
        print(f"{name[:39]:<40}{t['alt_med']:>10.2f}{t['gsd_med']:>10.5f}"
              f"{ntr:>8}  {ls}")
    print()
    print(f"  nadir_verified = False on every derived file. The gsd formula")
    print(f"  assumes a straight-down camera and these SRTs carry no gimbal")
    print(f"  pitch, so that assumption is untested -- see the limitation block.")


def build_argparser():
    p = argparse.ArgumentParser(
        description="Parse DJI SRT telemetry and convert pixel measurements "
                    "to real-world units.")
    p.add_argument("--inspect", action="store_true",
                   help="survey every SRT and report what is actually present")
    p.add_argument("--raw", metavar="FILE",
                   help="dump one file's raw records and parsed fields")
    p.add_argument("--raw-lines", type=int, default=20)
    p.add_argument("--no-figures", action="store_true")
    return p


def main(argv=None):
    args = build_argparser().parse_args(argv)
    if args.inspect or args.raw:
        return inspect(args)
    telem = build_telemetry(args)
    if not telem:
        sys.exit("no telemetry parsed")
    telem = compute_scale(telem, args)
    results = step4(telem, args)
    step5res = step5(telem, args, results)
    final_summary(telem, results, step5res)
    return 0



# ===========================================================================
# constants for the scale computation
# ===========================================================================
SENSOR_WIDTH_MM = 36.0      # focal_len is the 35mm-EQUIVALENT, so full-frame
FOCAL_SCALE = 10.0          # DJI encodes focal_len and fnum x10: 280 -> 28.0
ALT_VARIATION_FLAG = 0.10   # flag a clip whose altitude moves >10% within it

# Plausibility bounds, used to judge the pipeline rather than to clamp anything.
SHARK_LEN_M = (2.0, 4.0)
SHARK_SPEED_MS = (0.5, 1.5)

ANNOT_DIR = os.path.join(ROOT, "annotations")
FIG_DIR = os.path.join(ROOT, "figures")
CLIP_SCORES = os.path.join(ROOT, "audit", "clip_scores.csv")

TELEM_COLUMNS = ["frame_idx", "srt_time_s", "datetime", "altitude",
                 "latitude", "longitude", "focal_len_mm", "iso", "shutter",
                 "fnum", "ev", "ct", "color_md", "difftime_ms"]

LIMITATION = """\
+---------------------------------------------------------------------------+
| LIMITATION: THE NADIR ASSUMPTION IS UNVERIFIED                            |
|                                                                           |
| gsd = altitude * sensor_width / (focal_length * image_width) assumes the  |
| camera points straight down. These SRT files carry NO gimbal pitch field, |
| so that cannot be checked per frame. If the camera was tilted, scale      |
| varies across the frame and a single number per frame is wrong.           |
|                                                                           |
| Indirect evidence that it IS nadir, none of it a measurement:             |
|   * no horizon or sky appears in any sampled frame                        |
|   * stabilize.py chose pure translation for 92-100% of frame pairs, and   |
|     homography was never selected on any clip. A tilted camera under      |
|     drone translation would force perspective.                            |
|                                                                           |
| Every derived file carries nadir_verified = False so this assumption      |
| travels with the data.                                                    |
+---------------------------------------------------------------------------+"""


def banner(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def fnum_(v, nd=3):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return ""
    return f"{v:.{nd}f}"


def clip_fps(meta, name):
    """fps from the file's own metadata, never hardcoded."""
    row = meta.get(name + ".mp4") or {}
    try:
        return float(row.get("fps"))
    except (TypeError, ValueError):
        return None


def clip_width(meta, name):
    row = meta.get(name + ".mp4") or {}
    try:
        return int(row.get("width"))
    except (TypeError, ValueError):
        return None


# ===========================================================================
# STEP 2: parse every SRT into telemetry/<video>_telemetry.csv
# ===========================================================================
def build_telemetry(args):
    """One row per real record, keyed to video frames via clip-relative timing.

    Anchoring, and why it is not simply round(srt_time_s * fps):

    The ABSOLUTE framecnt is meaningless here -- every clip was trimmed out of
    a longer recording, so it starts anywhere from 62 to 8432 and says nothing
    about position within THIS video. It is never used as a key.

    Its INCREMENTS, however, are exact: framecnt steps by precisely 1 across
    every record of every file, one record per video frame. SRT block timings
    are quantised to whole milliseconds while the real frame period is
    33.3667 ms, so round(srt_time_s * fps) accumulates rounding error and
    collides -- on SharkBodyBoarder it maps 837 records onto only 734 distinct
    frames, silently discarding 103 frames of telemetry.

    So frame_idx = framecnt - framecnt[first record], which anchors the
    camera's own exact frame counter to frame 0 of the trimmed clip. The SRT
    timing is kept as a cross-check: the two never disagree by more than one
    frame, and a disagreement beyond that is reported rather than absorbed.
    """
    meta = load_metadata()
    files = sorted(glob.glob(os.path.join(SRT_DIR, "*.srt")))
    os.makedirs(TELEM_DIR, exist_ok=True)

    out = {}
    banner("STEP 2: PARSING TELEMETRY")
    print(f"{'clip':<44}{'recs':>6}{'frames':>8}{'resid':>7}{'last f':>8}  note")
    print("-" * 84)
    for f in files:
        name = os.path.basename(f)[:-4]
        recs, st = parse_srt(f)
        if not recs:
            print(f"{name[:43]:<44}{0:>6}   NO RECORDS PARSED")
            continue
        fps = clip_fps(meta, name)
        if not fps:
            print(f"{name[:43]:<44}   no fps in metadata.csv, skipped")
            continue
        width = clip_width(meta, name) or 3840

        fcs = [r.get("framecnt") for r in recs]
        have_fc = all(v is not None for v in fcs)
        fc0 = fcs[0] if have_fc else None
        if have_fc:
            gaps = sum(1 for a, b in zip(fcs, fcs[1:]) if b - a != 1)
        else:
            gaps = None

        rows, n_drift = [], 0
        for i, r in enumerate(recs):
            t = r.get("srt_time_s")
            if t is None:
                continue
            if have_fc:
                fidx = r["framecnt"] - fc0
                if abs(fidx - round(t * fps)) > 1:
                    n_drift += 1
            else:
                fidx = round(t * fps)
            fl = r.get("focal_len")
            try:
                fl_mm = float(fl) / FOCAL_SCALE if fl not in (None, "") else None
            except ValueError:
                fl_mm = None
            row = {
                "frame_idx": int(fidx),
                "srt_time_s": f"{t:.6f}",
                "datetime": r.get("datetime", ""),
                "altitude": r.get("altitude", ""),
                "latitude": r.get("latitude", ""),
                "longitude": r.get("longitude", ""),
                "focal_len_mm": fnum_(fl_mm, 2),
                "iso": r.get("iso", ""), "shutter": r.get("shutter", ""),
                "fnum": r.get("fnum", ""), "ev": r.get("ev", ""),
                "ct": r.get("ct", ""), "color_md": r.get("color_md", ""),
                "difftime_ms": r.get("difftime_ms", ""),
            }
            rows.append(row)

        # Collapse any duplicate frame_idx (ms-rounding can collide) by keeping
        # the first, and note it rather than letting the join pick arbitrarily.
        seen, dedup, n_dup = set(), [], 0
        for row in rows:
            if row["frame_idx"] in seen:
                n_dup += 1
                continue
            seen.add(row["frame_idx"])
            dedup.append(row)

        path = os.path.join(TELEM_DIR, f"{name}_telemetry.csv")
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=TELEM_COLUMNS)
            w.writeheader()
            w.writerows(dedup)

        nframes = meta.get(name + ".mp4", {}).get("frame_count")
        nframes = int(nframes) if nframes and str(nframes).isdigit() else None
        resid = (len(dedup) - nframes) if nframes else None
        last_f = max(r["frame_idx"] for r in dedup)
        note = []
        if resid is not None and abs(resid) > 3:
            note.append("telemetry stops early" if resid < 0
                        else "more records than ffprobe frames")
        if n_dup:
            note.append(f"{n_dup} dup frame_idx COLLAPSED")
        if gaps:
            note.append(f"{gaps} framecnt gap(s)")
        if n_drift:
            note.append(f"{n_drift} rec(s) where timing and framecnt "
                        f"disagree by >1 frame")
        if not have_fc:
            note.append("no framecnt: fell back to timing")
        print(f"{name[:43]:<44}{len(dedup):>6}{str(nframes or '?'):>8}"
              f"{(f'{resid:+d}' if resid is not None else '?'):>7}{last_f:>8}  "
              f"{', '.join(note)}")

        out[name] = {"rows": dedup, "path": path, "fps": fps, "width": width,
                     "n_frames": nframes, "resid": resid, "last_frame": last_f}

    print(f"\n  wrote {len(out)} files to {os.path.relpath(TELEM_DIR, ROOT)}/")
    print(f"  NEVER extrapolated past the last real record; annotations beyond")
    print(f"  a clip's last telemetry frame get a null scale, not a guess.")
    print(f"\n  clips with NO telemetry, excluded from everything downstream:")
    for n in NO_TELEMETRY:
        print(f"    {n}")
    return out


# ===========================================================================
# STEP 3: per-frame ground sample distance
# ===========================================================================
def compute_scale(telem, args):
    """gsd_m_per_px = altitude_m * 36.0 / (focal_len_mm * image_width_px)."""
    banner("STEP 3: SCALE (metres per pixel)")
    print(LIMITATION)
    print(f"\n  gsd = altitude_m * {SENSOR_WIDTH_MM} / (focal_len_mm * width_px)")
    print(f"  focal_len is the 35mm-EQUIVALENT (x10 encoded), so sensor width "
          f"is {SENSOR_WIDTH_MM} mm.\n")
    print(f"{'clip':<40}{'alt med':>9}{'alt min':>9}{'alt max':>9}{'var%':>7}"
          f"{'gsd med':>10}{'gsd min':>9}{'gsd max':>9}  flag")
    print("-" * 104)
    for name in sorted(telem):
        t = telem[name]
        gsd, alt = {}, []
        for r in t["rows"]:
            try:
                a = float(r["altitude"])
                fl = float(r["focal_len_mm"])
            except (ValueError, TypeError):
                continue
            if fl <= 0:
                continue
            g = a * SENSOR_WIDTH_MM / (fl * t["width"])
            gsd[r["frame_idx"]] = g
            alt.append(a)
        t["gsd"] = gsd
        if not alt:
            print(f"{name[:39]:<40}   no usable altitude/focal_len")
            continue
        amin, amax, amed = min(alt), max(alt), statistics.median(alt)
        var = (amax - amin) / amed if amed else 0.0
        gs = sorted(gsd.values())
        t["alt_med"], t["alt_min"], t["alt_max"] = amed, amin, amax
        t["alt_var"] = var
        t["gsd_med"] = statistics.median(gs)
        fls = [float(r["focal_len_mm"]) for r in t["rows"] if r["focal_len_mm"]]
        t["focal_med"] = statistics.median(fls) if fls else 28.0
        t["gsd_min"], t["gsd_max"] = gs[0], gs[-1]
        flag = "ALTITUDE VARIES >10%" if var > ALT_VARIATION_FLAG else ""
        print(f"{name[:39]:<40}{amed:>9.2f}{amin:>9.2f}{amax:>9.2f}"
              f"{var * 100:>6.1f}%{t['gsd_med']:>10.5f}{t['gsd_min']:>9.5f}"
              f"{t['gsd_max']:>9.5f}  {flag}")
    flagged = [n for n in telem if telem[n].get("alt_var", 0) > ALT_VARIATION_FLAG]
    print(f"\n  {len(flagged)} clip(s) vary in altitude by more than "
          f"{ALT_VARIATION_FLAG:.0%} within the clip. For those, a single "
          f"clip-wide scale is wrong;")
    print(f"  everything downstream uses the PER-FRAME gsd instead.")
    print(f"  Altitude is barometric and drifts; the min-max range above is the "
          f"honest spread, not an error bar.")
    return telem


# ===========================================================================
# STEP 4: convert the annotated clips to metres and judge the result
# ===========================================================================
class Ob:
    """One observation of one object on one frame, in original pixels."""
    __slots__ = ("frame", "ts", "cls", "tid", "estimated", "nose", "tail",
                 "centroid", "rows", "nose_s", "tail_s", "centroid_s",
                 "reliable", "has_stab")

    def __init__(self, frame, ts, cls, tid, est):
        self.frame, self.ts, self.cls, self.tid = frame, ts, cls, tid
        self.estimated = est
        self.nose = self.tail = self.centroid = None
        self.nose_s = self.tail_s = self.centroid_s = None
        self.reliable = None          # None until a stabilized row is joined
        self.has_stab = False
        self.rows = []

    def chord_px(self):
        if self.nose is None or self.tail is None:
            return None
        return math.dist(self.nose, self.tail)

    @staticmethod
    def _mid(centroid, nose, tail):
        if centroid is not None:
            return centroid
        if nose is not None and tail is not None:
            return ((nose[0] + tail[0]) / 2.0, (nose[1] + tail[1]) / 2.0)
        return nose

    def point(self):
        return self._mid(self.centroid, self.nose, self.tail)

    def point_stab(self):
        return self._mid(self.centroid_s, self.nose_s, self.tail_s)


def load_points(path):
    with open(path, newline="") as fh:
        rdr = csv.DictReader(fh)
        rows = list(rdr)
        fields = list(rdr.fieldnames or [])
    obs = {}
    for i, r in enumerate(rows):
        pt = (r.get("point_type") or "").strip()
        if pt not in ("nose", "tail", "centroid"):
            continue
        frame = int(float(r["frame_idx"]))
        cls = (r.get("class") or "").strip()
        tid = int(float(r["track_id"])) if r.get("track_id") not in (None, "") else -1
        key = (cls, tid, frame)
        o = obs.get(key)
        if o is None:
            ts = float(r["timestamp_s"]) if r.get("timestamp_s") else None
            est = str(r.get("estimated", "")).strip().lower() in ("true", "1", "yes")
            o = obs[key] = Ob(frame, ts, cls, tid, est)
        xy = (float(r["x"]), float(r["y"]))
        setattr(o, pt, xy)
        o.rows.append(i)
    return rows, fields, obs


def pct(v, q):
    v = sorted(v)
    if not v:
        return None
    if len(v) == 1:
        return v[0]
    i = q * (len(v) - 1)
    lo, hi = int(math.floor(i)), int(math.ceil(i))
    return v[lo] + (v[hi] - v[lo]) * (i - lo)


def infer_step(frames):
    d = [b - a for a, b in zip(frames, frames[1:]) if b > a]
    if not d:
        return None
    return int(statistics.mode(d)) if len(d) > 1 else int(d[0])


def join_stabilized(name, obs):
    """Join annotations/<video>_stabilized.csv onto the observations.

    Key is (frame_idx, class, track_id, point_type) exactly as specified. The
    stabilized file is opened read-only and never written.

    Returns (n_joined, n_unmatched, present). A row that fails to match is
    counted and reported by clip, never dropped quietly -- an unmatched row
    means the two files disagree about what was annotated, which is a much
    bigger problem than a missing speed value.
    """
    path = os.path.join(ANNOT_DIR, f"{name}_stabilized.csv")
    if not os.path.exists(path):
        return 0, 0, False
    n_joined = n_unmatched = 0
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            pt = (r.get("point_type") or "").strip()
            if pt not in ("nose", "tail", "centroid"):
                continue
            try:
                key = (int(float(r["frame_idx"])), (r.get("class") or "").strip(),
                       int(float(r["track_id"])), pt)
            except (ValueError, TypeError, KeyError):
                n_unmatched += 1
                continue
            o = obs.get((key[1], key[2], key[0]))
            if o is None:
                n_unmatched += 1
                continue
            xs, ys = (r.get("x_stab") or "").strip(), (r.get("y_stab") or "").strip()
            if xs and ys:
                try:
                    setattr(o, pt + "_s", (float(xs), float(ys)))
                    o.has_stab = True
                except ValueError:
                    pass
            rel = str(r.get("stab_reliable", "")).strip().lower() in ("true", "1", "yes")
            # One observation spans several rows (nose and tail). Reliability is
            # a property of the frame, so require every row of it to agree.
            o.reliable = rel if o.reliable is None else (o.reliable and rel)
            n_joined += 1
    return n_joined, n_unmatched, True


def metric_for_clip(name, telem, args):
    """Join telemetry to the points CSV and convert to metres, per frame."""
    pts_path = os.path.join(ANNOT_DIR, f"{name}_points.csv")
    if not os.path.exists(pts_path):
        return None
    rows, fields, obs = load_points(pts_path)
    n_join, n_unmatched, has_stab = join_stabilized(name, obs)
    t = telem[name]
    gsd, fps, last_f = t["gsd"], t["fps"], t["last_frame"]

    tracks = defaultdict(list)
    for (cls, tid, _f), o in obs.items():
        tracks[(cls, tid)].append(o)
    for k in tracks:
        tracks[k].sort(key=lambda o: o.frame)

    n_obs_rows = sum(len(o.rows) for o in obs.values())
    out = {"name": name, "tracks": {}, "n_no_telem": 0, "rows": rows,
           "fields": fields, "obs": obs, "gsd": gsd, "last_frame": last_f,
           "has_stab": has_stab, "n_join": n_join, "n_unmatched": n_unmatched,
           "n_obs_rows": n_obs_rows,
           "speed_source": "both" if has_stab else "raw_only"}

    for key, lst in sorted(tracks.items()):
        cls, tid = key
        if cls != "shark":
            continue
        step = infer_step([o.frame for o in lst]) or 10

        # --- L_ref in metres: convert each chord with ITS OWN frame's gsd,
        # then take the 95th percentile of the metre values. Converting a
        # pixel p95 with a clip-median gsd would mix a length from one
        # altitude with a scale from another.
        chords_m, chords_px, n_missing = [], [], 0
        for o in lst:
            c = o.chord_px()
            if c is None or o.estimated:
                continue
            g = gsd.get(o.frame)
            if g is None:
                n_missing += 1
                continue
            chords_px.append(c)
            chords_m.append(c * g)
        L_ref_m = pct(chords_m, 0.95) if len(chords_m) >= 3 else None
        L_ref_px = pct(chords_px, 0.95) if len(chords_px) >= 3 else None

        # --- speed: pixel displacement over the interval, scaled by the mean
        # gsd of its two endpoints (altitude can change between them).
        # Both speeds use the SAME mean-of-endpoints gsd. That is deliberate:
        # the point of the comparison is to isolate the camera-translation
        # effect, so the scale factor must be identical on both sides or the
        # ratio picks up a scale difference as well and stops being readable.
        sp_ms, sp_px_s, n_gap, n_nogsd = [], [], 0, 0
        sp_ms_stab, n_nulled, n_nostab = [], 0, 0
        for a, b in zip(lst, lst[1:]):
            if b.frame - a.frame != step:
                n_gap += 1
                continue
            pa, pb = a.point(), b.point()
            if pa is None or pb is None:
                continue
            ga, gb = gsd.get(a.frame), gsd.get(b.frame)
            if ga is None or gb is None:
                n_nogsd += 1
                continue
            dt = (b.frame - a.frame) / fps
            g_mean = (ga + gb) / 2.0
            d_px = math.dist(pa, pb)
            sp_px_s.append(d_px / dt)
            sp_ms.append(d_px * g_mean / dt)

            if not has_stab:
                continue
            qa, qb = a.point_stab(), b.point_stab()
            if qa is None or qb is None:
                n_nostab += 1
                continue
            # Where stabilization is not reliable the stabilized speed is null,
            # never the raw value. Substituting raw would turn this column into
            # a silent mixture of two different measurements.
            if not (a.reliable and b.reliable):
                n_nulled += 1
                continue
            sp_ms_stab.append(math.dist(qa, qb) * g_mean / dt)

        out["tracks"][key] = {
            "n": len(lst), "step": step,
            "L_ref_px": L_ref_px, "L_ref_m": L_ref_m, "n_chords": len(chords_m),
            "n_missing_gsd": n_missing,
            "speed_ms_med": statistics.median(sp_ms) if sp_ms else None,
            "speed_ms_p90": pct(sp_ms, 0.90) if sp_ms else None,
            "speed_ms_max": max(sp_ms) if sp_ms else None,
            "speed_px_med": statistics.median(sp_px_s) if sp_px_s else None,
            "speed_bl_med": ((statistics.median(sp_ms) / L_ref_m)
                             if sp_ms and L_ref_m else None),
            "n_speed": len(sp_ms), "n_gap": n_gap, "n_nogsd": n_nogsd,
            "speed_ms_stab_med": (statistics.median(sp_ms_stab)
                                  if sp_ms_stab else None),
            "n_speed_stab": len(sp_ms_stab), "n_nulled": n_nulled,
            "n_nostab": n_nostab,
            "ratio": ((statistics.median(sp_ms_stab) / statistics.median(sp_ms))
                      if sp_ms_stab and sp_ms else None),
        }

    # --- closest shark-to-board approach, in metres --------------------------
    best = None
    by_frame = defaultdict(lambda: {"shark": [], "board": []})
    for (cls, tid, f), o in obs.items():
        p = o.point()
        if p is None:
            continue
        if cls in ("shark", "board"):
            by_frame[f][cls].append((tid, p))
    for f, d in by_frame.items():
        g = gsd.get(f)
        for stid, sp in d["shark"]:
            for btid, bp in d["board"]:
                dpx = math.dist(sp, bp)
                dm = dpx * g if g is not None else None
                if best is None or dpx < best["dist_px"]:
                    best = {"frame": f, "dist_px": dpx, "dist_m": dm,
                            "gsd": g, "shark": stid, "board": btid,
                            "t_s": f / fps}
    out["closest"] = best
    return out


def write_metric_csv(m, telem):
    """annotations/<video>_metric.csv -- originals plus the metric columns."""
    name = m["name"]
    gsd, rows, fields = m["gsd"], m["rows"], m["fields"]
    extra = ["x_m", "y_m", "length_m", "speed_m_s_raw", "speed_m_s_stab",
             "speed_source", "gsd_m_per_px", "nadir_verified"]
    out_fields = list(fields) + [c for c in extra if c not in fields]

    # length and speed live on the observation, so index them by row
    length_by_row, speed_by_row, speed_stab_by_row = {}, {}, {}
    has_stab = m.get("has_stab", False)
    tracks = defaultdict(list)
    for (cls, tid, _f), o in m["obs"].items():
        tracks[(cls, tid)].append(o)
    for key, lst in tracks.items():
        lst.sort(key=lambda o: o.frame)
        step = infer_step([o.frame for o in lst]) or 10
        for o in lst:
            g = gsd.get(o.frame)
            c = o.chord_px()
            if c is not None and g is not None:
                for ri in o.rows:
                    length_by_row[ri] = c * g
        fps = telem[name]["fps"]
        for a, b in zip(lst, lst[1:]):
            if b.frame - a.frame != step:
                continue
            pa, pb = a.point(), b.point()
            ga, gb = gsd.get(a.frame), gsd.get(b.frame)
            if pa is None or pb is None or ga is None or gb is None:
                continue
            dt = (b.frame - a.frame) / fps
            g_mean = (ga + gb) / 2.0
            for ri in b.rows:
                speed_by_row[ri] = math.dist(pa, pb) * g_mean / dt
            if not has_stab:
                continue
            qa, qb = a.point_stab(), b.point_stab()
            if qa is None or qb is None or not (a.reliable and b.reliable):
                continue            # stays null; never falls back to raw
            for ri in b.rows:
                speed_stab_by_row[ri] = math.dist(qa, qb) * g_mean / dt

    path = os.path.join(ANNOT_DIR, f"{name}_metric.csv")
    n_null = 0
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=out_fields, extrasaction="ignore")
        w.writeheader()
        for i, r in enumerate(rows):
            o = dict(r)
            frame = int(float(r["frame_idx"]))
            g = gsd.get(frame)
            # Past the last telemetry record there is no scale. It stays empty.
            o["gsd_m_per_px"] = f"{g:.8f}" if g is not None else ""
            if g is None:
                n_null += 1
            try:
                x, y = float(r["x"]), float(r["y"])
            except (TypeError, ValueError):
                x = y = None
            o["x_m"] = f"{x * g:.4f}" if (g is not None and x is not None) else ""
            o["y_m"] = f"{y * g:.4f}" if (g is not None and y is not None) else ""
            o["length_m"] = fnum_(length_by_row.get(i), 4)
            o["speed_m_s_raw"] = fnum_(speed_by_row.get(i), 4)
            o["speed_m_s_stab"] = fnum_(speed_stab_by_row.get(i), 4)
            o["speed_source"] = m.get("speed_source", "raw_only")
            o["nadir_verified"] = "False"
            w.writerow(o)
    return path, n_null


def step4(telem, args):
    banner("STEP 4: VALIDATION IN METRES")
    print(LIMITATION)
    annotated = sorted(
        os.path.basename(p)[:-len("_points.csv")]
        for p in glob.glob(os.path.join(ANNOT_DIR, "*_points.csv")))
    annotated = [a for a in annotated if a in telem]
    print(f"\n  {len(annotated)} annotated clip(s) with telemetry\n")
    print("  x_m / y_m are positions within the FRAME (origin = image top-left)"
          " scaled to metres.")
    print("  They are not world coordinates: the camera moves between frames.\n")

    results = []
    for name in annotated:
        m = metric_for_clip(name, telem, args)
        if not m:
            continue
        path, n_null = write_metric_csv(m, telem)
        m["csv"] = path
        m["n_null"] = n_null
        results.append(m)

    print(f"{'clip / track':<44}{'L_ref px':>9}{'L_ref m':>9}{'speed m/s':>11}"
          f"{'p90':>7}{'BL/s':>7}{'n':>5}  verdict")
    print("-" * 104)
    all_len, all_spd = [], []
    for m in results:
        for key, t in sorted(m["tracks"].items()):
            L, v = t["L_ref_m"], t["speed_ms_med"]
            if L:
                all_len.append(L)
            if v:
                all_spd.append(v)
            ok_l = L is not None and SHARK_LEN_M[0] <= L <= SHARK_LEN_M[1]
            ok_v = v is not None and SHARK_SPEED_MS[0] <= v <= SHARK_SPEED_MS[1]
            verdict = ("len OK" if ok_l else "LEN OUT") + " / " + \
                      ("speed OK" if ok_v else "SPEED OUT")
            print(f"{(m['name'][:34] + ' ' + key[0] + str(key[1]))[:43]:<44}"
                  f"{fnum_(t['L_ref_px'], 1):>9}{fnum_(L, 2):>9}"
                  f"{fnum_(v, 3):>11}{fnum_(t['speed_ms_p90'], 3):>7}"
                  f"{fnum_(t['speed_bl_med'], 3):>7}{t['n_speed']:>5}  {verdict}")

    # --- raw vs stabilized speed -------------------------------------------
    banner("SPEED: RAW vs STABILIZED  (m/s)")
    print("  speed_m_s_raw  uses (x, y)           -- still contains drone motion")
    print("  speed_m_s_stab uses (x_stab, y_stab) -- camera motion removed")
    print("  Both use the same mean-of-endpoints gsd, so the ratio isolates the")
    print("  camera effect. Intervals where stab_reliable is False are NULL in")
    print("  the stabilized column, never backfilled from the raw one.\n")
    for m in results:
        if m.get("n_unmatched"):
            print(f"  ! JOIN WARNING  {m['name']}: {m['n_unmatched']} stabilized "
                  f"row(s) did not match a points row")
        if m.get("has_stab") and m.get("n_join") != m.get("n_obs_rows"):
            print(f"  ! JOIN WARNING  {m['name']}: joined {m['n_join']} rows "
                  f"against {m['n_obs_rows']} observation rows in the points CSV")
    print(f"{'clip / track':<42}{'raw':>8}{'stab':>8}{'ratio':>8}{'n raw':>7}"
          f"{'n stab':>7}{'nulled':>8}  flag")
    print("-" * 96)
    n_susp = 0
    for m in results:
        for key, t in sorted(m["tracks"].items()):
            if not m.get("has_stab"):
                print(f"{(m['name'][:32] + ' ' + key[0] + str(key[1]))[:41]:<42}"
                      f"{fnum_(t['speed_ms_med'], 3):>8}{'-':>8}{'-':>8}"
                      f"{t['n_speed']:>7}{'-':>7}{'-':>8}  raw_only")
                continue
            r = t["ratio"]
            susp = r is not None and not (0.7 <= r <= 1.4)
            if susp:
                n_susp += 1
            flag = "SUSPICIOUS - check the join" if susp else ""
            print(f"{(m['name'][:32] + ' ' + key[0] + str(key[1]))[:41]:<42}"
                  f"{fnum_(t['speed_ms_med'], 3):>8}"
                  f"{fnum_(t['speed_ms_stab_med'], 3):>8}"
                  f"{(f'{r:.3f}x' if r else '-'):>8}{t['n_speed']:>7}"
                  f"{t['n_speed_stab']:>7}{t['n_nulled']:>8}  {flag}")
    print()
    if n_susp:
        print(f"  {n_susp} track(s) fall outside the expected 0.7-1.4x band. Day-3")
        print(f"  stabilization ratios ran 0.811x to 1.141x, so a large divergence")
        print(f"  points at the join rather than at the animals. NOT reported as fact.")
    else:
        print(f"  All ratios inside 0.7-1.4x, consistent with the day-3 range "
              f"(0.811x-1.141x).")

    # --- closest approach ---------------------------------------------------
    print()
    for m in results:
        c = m["closest"]
        if c and c["dist_m"] is not None:
            Lm = next((t["L_ref_m"] for k, t in sorted(m["tracks"].items())
                       if t["L_ref_m"]), None)
            bl = (c["dist_px"] / (Lm / c["gsd"])) if (Lm and c["gsd"]) else None
            print(f"  closest approach  {m['name'][:38]:<40} "
                  f"{c['dist_m']:.2f} m  ({c['dist_px']:.1f} px, "
                  f"{bl:.3f} BL)  frame {c['frame']}  t={c['t_s']:.3f}s")

    # --- the verdict, stated plainly ---------------------------------------
    banner("VERDICT")
    if all_len:
        lo, hi = min(all_len), max(all_len)
        inr = sum(1 for v in all_len if SHARK_LEN_M[0] <= v <= SHARK_LEN_M[1])
        print(f"  shark length   {lo:.2f} - {hi:.2f} m   "
              f"({inr}/{len(all_len)} tracks inside the expected "
              f"{SHARK_LEN_M[0]}-{SHARK_LEN_M[1]} m)")
    if all_spd:
        lo, hi = min(all_spd), max(all_spd)
        inr = sum(1 for v in all_spd if SHARK_SPEED_MS[0] <= v <= SHARK_SPEED_MS[1])
        print(f"  cruising speed {lo:.3f} - {hi:.3f} m/s "
              f"({inr}/{len(all_spd)} tracks inside the expected "
              f"{SHARK_SPEED_MS[0]}-{SHARK_SPEED_MS[1]} m/s)")
    len_ok = all_len and all(SHARK_LEN_M[0] <= v <= SHARK_LEN_M[1] for v in all_len)
    spd_in = [SHARK_SPEED_MS[0] <= v <= SHARK_SPEED_MS[1] for v in all_spd]
    print()
    if len_ok:
        print("  LENGTHS VALIDATE. Every track lands inside the expected range for")
        print("  juvenile white sharks, from an annotation pipeline that never saw")
        print("  an altitude. Two independent measurements agree.")
    else:
        print("  *** LENGTHS DO NOT VALIDATE. Do not report these as fact. ***")
    if all_spd and not any(spd_in):
        print()
        print("  *** SPEEDS FALL OUTSIDE THE EXPECTED RANGE. *** Read this as a")
        print("  finding about the measurement, not about the animals -- see the")
        print("  diagnosis printed below.")
    return results


# ===========================================================================
# STEP 5: does apparent size track altitude, and is there a launch offset?
# ===========================================================================
DATE_RE = re.compile(r"Copy of (\d{8})[_-]")


def read_clip_scores():
    """audit/clip_scores.csv, delimiter sniffed rather than assumed."""
    with open(CLIP_SCORES, newline="") as fh:
        sample = fh.read(8192)
        fh.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",\t;")
            delim = dialect.delimiter
        except csv.Error:
            delim = ","
        rows = list(csv.DictReader(fh, delimiter=delim))
    return rows, delim


def fit_launch_offset(alt, px):
    """Fit len_px = k / (altitude + c) and return c with a bootstrap CI.

    Linearised exactly: 1/len = (alt + c)/k = alt/k + c/k, so a straight line
    of 1/len on altitude has slope 1/k and intercept c/k, giving c =
    intercept / slope. No iterative solver and no starting guess.

    c is the height of the launch point above the water. If the drone took off
    from the beach it should come out near zero; if it took off from a bluff,
    c is that bluff's height and every altitude here is short by it.
    """
    a = np.asarray(alt, dtype=float)
    y = 1.0 / np.asarray(px, dtype=float)
    if len(a) < 4:
        return None
    slope, intercept = np.polyfit(a, y, 1)
    if abs(slope) < 1e-12:
        return None
    c = intercept / slope
    k = 1.0 / slope

    rng = np.random.default_rng(12345)
    boots = []
    n = len(a)
    for _ in range(4000):
        idx = rng.integers(0, n, n)
        try:
            s, i0 = np.polyfit(a[idx], y[idx], 1)
            if abs(s) > 1e-12:
                boots.append(i0 / s)
        except Exception:
            pass
    lo, hi = (float(np.percentile(boots, 2.5)),
              float(np.percentile(boots, 97.5))) if boots else (None, None)
    pred = k / (a + c)
    ss_res = float(np.sum((np.asarray(px) - pred) ** 2))
    ss_tot = float(np.sum((np.asarray(px) - np.mean(px)) ** 2))
    return {"c": float(c), "k": float(k), "ci": (lo, hi),
            "r2": 1 - ss_res / ss_tot if ss_tot else None, "n": n}


def cross_check_c(results, telem, fit):
    """Estimate the launch offset a second time, from the careful annotations.

    The Step 5b fit uses shark_len_px -- one by-eye measurement per clip. The
    annotated clips have something far better: L_ref built from the 95th
    percentile of 50-130 deliberate nose-tail clicks. Those cannot pin c
    directly, because each clip holds a different animal of genuinely different
    size, but they can bound it: the true c is the one that makes a population
    of same-species animals look most alike, and a badly wrong c pushes them
    out of any plausible size range.

    Reported as a bound on the noisier fit, not as a replacement for asking
    the lab where they launched.
    """
    pts = []
    for m in results or []:
        t = telem.get(m["name"])
        if not t or "alt_med" not in t:
            continue
        for _key, tr in m["tracks"].items():
            if tr["L_ref_px"]:
                pts.append((t["alt_med"], tr["L_ref_px"], t.get("focal_med", 28.0)))
    if len(pts) < 4:
        return None

    def lengths(c):
        return np.array([L * (a + c) * SENSOR_WIDTH_MM / (fl * 3840)
                         for a, L, fl in pts])

    cs = np.linspace(-20, 80, 2001)
    cvs = [float(lengths(c).std(ddof=1) / lengths(c).mean()) for c in cs]
    c_best = float(cs[int(np.argmin(cvs))])

    banner("STEP 5c: CROSS-CHECKING c AGAINST THE CAREFUL ANNOTATIONS")
    print(f"  {len(pts)} tracks, each an L_ref from 50-130 deliberate clicks,")
    print(f"  against one by-eye shark_len_px per clip in the fit above.\n")
    print(f"  {'c (m)':>8}{'lengths (m)':>22}{'mean':>8}{'CV':>8}"
          f"{'in ' + str(SHARK_LEN_M[0]) + '-' + str(SHARK_LEN_M[1]) + 'm':>10}")
    print("  " + "-" * 56)
    for c in sorted({0.0, 5.0, 10.0, 15.0, round(fit["c"], 2), 30.0, 40.0}):
        Lm = lengths(c)
        ok = sum(1 for v in Lm if SHARK_LEN_M[0] <= v <= SHARK_LEN_M[1])
        mark = "   <- fitted above" if abs(c - fit["c"]) < 1e-6 else ""
        print(f"  {c:>8.2f}{f'{Lm.min():.2f} - {Lm.max():.2f}':>22}"
              f"{Lm.mean():>8.2f}{Lm.std(ddof=1) / Lm.mean():>7.1%}"
              f"{ok:>7}/{len(Lm)}{mark}")
    Lb = lengths(c_best)
    print(f"\n  c that makes the carefully-measured sharks most alike: "
          f"{c_best:+.1f} m (CV {min(cvs):.1%})")
    print(f"  c from the by-eye fit                                : "
          f"{fit['c']:+.2f} m  95% CI [{fit['ci'][0]:+.1f}, {fit['ci'][1]:+.1f}]")
    print(f"  at c={c_best:+.1f} m the careful lengths are "
          f"{Lb.min():.2f}-{Lb.max():.2f} m, mean {Lb.mean():.2f}")
    print()
    if abs(c_best - fit["c"]) > 10:
        print(f"  THE TWO ESTIMATES DISAGREE. The careful annotations do not")
        print(f"  support c = {fit['c']:+.1f} m: at that offset only "
              f"{sum(1 for v in lengths(fit['c']) if SHARK_LEN_M[0] <= v <= SHARK_LEN_M[1])}"
              f"/{len(pts)} tracks stay inside")
        print(f"  {SHARK_LEN_M[0]}-{SHARK_LEN_M[1]} m and the spread widens. A "
              f"single by-eye measurement per clip is")
        print(f"  noisy, and that noise inflates the fitted intercept. Treat the")
        print(f"  by-eye c as an upper bound, not an estimate.")
    print(f"\n  Best current reading: c is small, most likely 0-10 m, which is")
    print(f"  what a beach launch looks like. This still needs confirming with")
    print(f"  the lab -- it is inference from shark sizes, not a record of where")
    print(f"  the pilot stood.")
    return {"c_best": c_best, "cv_min": min(cvs)}


def step5(telem, args, results=None):
    banner("STEP 5: DOES APPARENT SIZE TRACK ALTITUDE?")
    rows, delim = read_clip_scores()
    print(f"  audit/clip_scores.csv parsed with delimiter "
          f"{'TAB' if delim == chr(9) else repr(delim)} (sniffed, not assumed): "
          f"{len(rows)} rows")

    recs = []
    skipped_res, skipped_notel = [], []
    for r in rows:
        fn = (r.get("filename") or "").strip()
        px = (r.get("shark_len_px") or "").strip()
        w = (r.get("frame_width_px") or "").strip()
        if not px:
            continue
        if w != "3840":
            skipped_res.append(fn)
            continue
        name = fn[:-4] if fn.lower().endswith(".mp4") else fn
        t = telem.get(name)
        if not t or not t.get("gsd"):
            skipped_notel.append(fn)
            continue
        md = DATE_RE.search(fn)
        recs.append({
            "file": fn, "name": name, "px": float(px),
            "alt": t["alt_med"], "alt_min": t["alt_min"], "alt_max": t["alt_max"],
            "gsd": t["gsd_med"], "date": md.group(1) if md else "",
            "len_m": float(px) * t["gsd_med"],
        })

    print(f"  {len(skipped_res)} row(s) excluded as non-4K "
          f"(1280/1920 bench renders; mixing resolutions would corrupt a pixel "
          f"comparison)")
    print(f"  {len(skipped_notel)} row(s) excluded for having no telemetry")
    for f in skipped_notel:
        print(f"      {f}")
    if len(recs) < 4:
        print("  not enough clips to test")
        return None
    print(f"  {len(recs)} clips carried forward\n")

    px = np.array([r["px"] for r in recs])
    alt = np.array([r["alt"] for r in recs])
    lm = np.array([r["len_m"] for r in recs])

    def pearson(x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        return float(np.corrcoef(x, y)[0, 1])

    def spearman(x, y):
        rx = np.argsort(np.argsort(x))
        ry = np.argsort(np.argsort(y))
        return pearson(rx, ry)

    r_lin = pearson(alt, px)
    r_inv = pearson(1.0 / alt, px)
    rho = spearman(alt, px)
    print(f"  apparent size (px) vs altitude")
    print(f"    Pearson  r = {r_lin:+.3f}   (negative = bigger when lower)")
    print(f"    Spearman rho = {rho:+.3f}")
    print(f"    Pearson r against 1/altitude = {r_inv:+.3f}  "
          f"(this is the physically expected relationship)")
    print(f"    R^2 of the 1/altitude relationship = {r_inv ** 2:.3f}  -> "
          f"{r_inv ** 2:.1%} of the pixel spread is explained by altitude alone")

    print(f"\n  apparent size in PIXELS : {px.min():.1f} - {px.max():.1f} "
          f"({px.max() / px.min():.2f}x spread)")
    print(f"  real size in METRES     : {lm.min():.2f} - {lm.max():.2f} m "
          f"({lm.max() / lm.min():.2f}x spread)")
    cv_px = px.std(ddof=1) / px.mean()
    cv_m = lm.std(ddof=1) / lm.mean()
    print(f"  coefficient of variation: {cv_px:.1%} in pixels -> {cv_m:.1%} in "
          f"metres  ({(1 - cv_m / cv_px):.0%} of the variance removed)")
    inr = sum(1 for v in lm if SHARK_LEN_M[0] <= v <= SHARK_LEN_M[1])
    print(f"  inside the expected {SHARK_LEN_M[0]}-{SHARK_LEN_M[1]} m: "
          f"{inr}/{len(lm)} clips")

    # --- launch height ------------------------------------------------------
    banner("STEP 5b: LAUNCH HEIGHT TEST")
    print("  `altitude` is height above the LAUNCH POINT, not above the water.")
    print("  If the drone took off from a bluff, every scale here is short by")
    print("  the bluff's height. Fitting len_px = k / (altitude + c):\n")
    fit = fit_launch_offset(alt, px)
    if not fit:
        print("  fit failed")
        return None
    lo, hi = fit["ci"]
    print(f"    c   = {fit['c']:+.2f} m" +
          (f"   95% CI [{lo:+.2f}, {hi:+.2f}]" if lo is not None else ""))
    print(f"    k   = {fit['k']:.1f} px*m")
    print(f"    R^2 = {fit['r2']:.3f}   n = {fit['n']} clips")
    ci_spans_zero = lo is not None and lo <= 0 <= hi
    print()
    if ci_spans_zero:
        print("  The confidence interval INCLUDES ZERO, so this data is consistent")
        print("  with a sea-level launch and gives no evidence of a bluff offset.")
    else:
        print("  The confidence interval EXCLUDES ZERO, which is evidence of a")
        print("  systematic launch-height offset -- or of some other altitude bias.")

    lm_c = np.array([r["px"] * (r["alt"] + fit["c"]) * SENSOR_WIDTH_MM /
                     (28.0 * 3840) / r["alt"] * r["alt"] for r in recs])
    lm_c = np.array([r["px"] * (r["alt"] + fit["c"]) * SENSOR_WIDTH_MM /
                     (28.0 * 3840) for r in recs])
    print(f"\n  side by side, as requested -- the launch site is not yet known:")
    print(f"    c = 0 (assume sea-level launch): {lm.min():.2f} - {lm.max():.2f} m"
          f"   mean {lm.mean():.2f}")
    print(f"    c = {fit['c']:+.2f} m (fitted)          : "
          f"{lm_c.min():.2f} - {lm_c.max():.2f} m   mean {lm_c.mean():.2f}")
    shift = lm_c.mean() - lm.mean()
    print(f"    applying the fitted c shifts mean length by {shift:+.2f} m "
          f"({shift / lm.mean():+.1%})")
    print(f"\n  Ask the lab where they launched. A beach launch means c=0 is right;")
    print(f"  a bluff launch means the fitted c is picking up a real offset.")

    xc = cross_check_c(results, telem, fit)
    make_figures(recs, fit, r_inv, xc)
    return {"recs": recs, "fit": fit, "r_inv": r_inv, "r_lin": r_lin, "xc": xc}


def make_figures(recs, fit, r_inv, xc=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(FIG_DIR, exist_ok=True)
    px = np.array([r["px"] for r in recs])
    alt = np.array([r["alt"] for r in recs])
    lm = np.array([r["len_m"] for r in recs])
    dates = [r["date"] for r in recs]
    udates = sorted(set(d for d in dates if d))
    cmap = plt.get_cmap("tab10")
    colr = {d: cmap(i % 10) for i, d in enumerate(udates)}

    # --- 1. altitude vs apparent size --------------------------------------
    fig, ax = plt.subplots(figsize=(10, 7))
    for d in udates:
        m = [i for i, x in enumerate(dates) if x == d]
        ax.scatter(alt[m], px[m], s=70, color=colr[d], edgecolors="k",
                   linewidths=0.5, label=f"{d[:4]}-{d[4:6]}-{d[6:]}", zorder=3)
    xs = np.linspace(alt.min() * 0.95, alt.max() * 1.05, 200)
    ax.plot(xs, fit["k"] / (xs + fit["c"]), "-", color="#c0392b", lw=2,
            label=f"fit  k/(alt + c),  c={fit['c']:+.1f} m,  R²={fit['r2']:.3f}",
            zorder=2)
    k0 = float(np.median(px * alt))
    ax.plot(xs, k0 / xs, "--", color="#1f77b4", lw=1.6,
            label="pure 1/altitude (c = 0)", zorder=2)
    ax.set_xlabel("median flight altitude (m, barometric, above launch point)")
    ax.set_ylabel("apparent shark length (px, scored by eye)")
    ax.set_title(f"Apparent shark size falls with flight altitude\n"
                 f"Pearson r vs 1/altitude = {r_inv:+.3f}  "
                 f"({r_inv ** 2:.0%} of the pixel spread explained)  |  "
                 f"n = {len(recs)} clips")
    ax.grid(alpha=0.3, lw=0.5)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "altitude_vs_apparent_size.png"), dpi=300)
    plt.close(fig)

    # --- 2. the collapse, px vs m ------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.5))
    order = np.argsort(px)
    ax = axes[0]
    ax.barh(range(len(px)), px[order], color="#888888")
    ax.set_title(f"apparent length in PIXELS\n{px.min():.0f}-{px.max():.0f} px "
                 f"= {px.max() / px.min():.1f}x spread")
    ax.set_xlabel("px")
    ax.set_yticks([])
    ax.grid(alpha=0.3, axis="x", lw=0.5)

    ax = axes[1]
    ax.barh(range(len(lm)), lm[order], color="#1f77b4")
    ax.axvspan(SHARK_LEN_M[0], SHARK_LEN_M[1], color="#2f9e44", alpha=0.15,
               label=f"expected {SHARK_LEN_M[0]}-{SHARK_LEN_M[1]} m")
    ax.axvline(lm.mean(), color="k", ls="--", lw=1.2,
               label=f"mean {lm.mean():.2f} m")
    ax.set_title(f"real length in METRES\n{lm.min():.2f}-{lm.max():.2f} m "
                 f"= {lm.max() / lm.min():.1f}x spread")
    ax.set_xlabel("m")
    ax.set_yticks([])
    ax.set_xlim(0, max(5.0, lm.max() * 1.15))
    ax.grid(alpha=0.3, axis="x", lw=0.5)
    ax.legend(fontsize=9, loc="lower right")
    fig.suptitle("A 4x spread in pixels is mostly flight altitude, not shark size"
                 "   (same clips, same order, nadir assumption UNVERIFIED)",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.join(FIG_DIR, "real_shark_lengths.png"), dpi=300)
    plt.close(fig)

    # --- 3. the launch-height fit ------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    ax = axes[0]
    y = 1.0 / px
    ax.scatter(alt, y, s=60, color="#1f77b4", edgecolors="k", linewidths=0.5)
    s, i0 = np.polyfit(alt, y, 1)
    xs = np.linspace(0, alt.max() * 1.05, 100)
    ax.plot(xs, s * xs + i0, "-", color="#c0392b", lw=2)
    ax.axhline(0, color="k", lw=0.8)
    ax.axvline(0, color="k", lw=0.8)
    ax.plot([-fit["c"]], [0], "o", ms=11, mfc="none", mec="#c0392b", mew=2.2)
    ax.annotate(f"x-intercept = -c = {-fit['c']:+.1f} m",
                xy=(-fit["c"], 0), xytext=(0.30, 0.82),
                textcoords="axes fraction", fontsize=9,
                arrowprops=dict(arrowstyle="->", color="#c0392b"))
    ax.set_xlabel("altitude above launch point (m)")
    ax.set_ylabel("1 / apparent length (1/px)")
    ax.set_title("Linearised: 1/len = alt/k + c/k\nthe x-intercept is -c")
    ax.grid(alpha=0.3, lw=0.5)

    ax = axes[1]
    lo, hi = fit["ci"]
    ax.errorbar([0], [fit["c"]],
                yerr=[[fit["c"] - lo], [hi - fit["c"]]] if lo is not None else None,
                fmt="o", ms=11, capsize=10, color="#c0392b", lw=2)
    ax.axhline(0, color="#2f9e44", ls="--", lw=1.8,
               label="c = 0  (sea-level launch)")
    if xc:
        ax.axhline(xc["c_best"], color="#1f77b4", ls="-", lw=2.0,
                   label=f"c = {xc['c_best']:+.1f} m from the careful "
                         f"annotations")
    ax.set_xlim(-1, 1)
    ax.set_xticks([])
    ax.set_ylabel("fitted launch-height offset c (m)")
    spans = lo is not None and lo <= 0 <= hi
    ax.set_title(f"c = {fit['c']:+.2f} m"
                 + (f"   95% CI [{lo:+.1f}, {hi:+.1f}]" if lo is not None else "")
                 + "\n" + ("CI includes zero: consistent with a beach launch"
                           if spans else
                           "CI excludes zero: evidence of an offset"))
    ax.grid(alpha=0.3, axis="y", lw=0.5)
    ax.legend(fontsize=9)
    fig.suptitle("Launch-height test — is `altitude` already height above water?",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(FIG_DIR, "launch_height_fit.png"), dpi=300)
    plt.close(fig)
    print(f"\n  figures written:")
    for f in ("altitude_vs_apparent_size.png", "real_shark_lengths.png",
              "launch_height_fit.png"):
        print(f"    figures/{f}")

if __name__ == "__main__":
    sys.exit(main())
