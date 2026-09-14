# Drone footage audit — 20220209_NewFootage_Dr.Soto

First-pass data audit. Nothing here modifies or deletes the original zips.

## Install

```bash
brew install ffmpeg          # ffmpeg + ffprobe (required)
python3 -m pip install opencv-python pillow numpy   # already present on this machine
```

## Layout

```
extracted/<archive_name>/    one dir per source zip (all 10 share the same inner tree)
audit/metadata.csv           per-video: duration, resolution, fps, codec, bitrate, frames
audit/telemetry_summary.csv  per-clip DJI telemetry ranges + ground-sample-distance
audit/srt/<video>.srt        recovered per-frame telemetry, one file per clip
audit/contact_sheets/*.png   12-frame labeled review sheets
audit/clip_scores.csv        blank hand-scoring template (one row per video)
audit/frames/                full-resolution frame grabs (output of grab_frame.py)
audit/logs/                  run logs + failures.log
tools/                       the scripts
```

## Scripts

```bash
python3 tools/audit_inventory.py                 # rebuild metadata + telemetry + score template
python3 tools/contact_sheets.py                  # build all sheets (skips existing)
python3 tools/contact_sheets.py --force --frames 16 --tile-width 560
python3 tools/contact_sheets.py --only SharkSUP  # substring filter

python3 tools/grab_frame.py VIDEO --time 00:01:23.5   # full-res PNG, no downscaling
python3 tools/grab_frame.py VIDEO --frame 2504
python3 tools/grab_frame.py VIDEO --frame 2504 --exact

python3 tools/measure.py VIDEO --frame 908        # click nose/tail -> clip_scores.csv
python3 tools/measure.py VIDEO --time 00:00:30.309
python3 tools/measure.py --image audit/frames/F.png --video VIDEO
```

### measure.py

Click the nose and the tail; the pixel length is written straight into
`clip_scores.csv`. Scrub the video in the window with the arrow keys — no frame
numbers to look up or type.

```bash
python3 tools/measure.py --all                 # walk every clip; save advances
python3 tools/measure.py --all --skip-done     # only clips not yet filled in
python3 tools/measure.py --all --skip-tracking # skip the 18 Tracking/ renders
python3 tools/measure.py --all --only 20210910 # filename substring filter
python3 tools/measure.py VIDEO                 # a single clip
```

| key | action | | key | action |
|---|---|---|---|---|
| left click | place nose, then tail | | `+` `-` | zoom in / out |
| `z` / `r` | undo point / reset | | `1` / `f` | zoom 100% / fit |
| left,right | step 1 frame | | right-drag | pan |
| up,down | step 10 frames | | `d` | toggle left-drag pan |
| `[` `]` | step 1 second | | `s` | save and go to next clip |
| `g` + digits + Enter | jump to frame | | `n` / `q` | next clip / quit |

Each save writes `shark_len_px` to the matching `clip_scores.csv` row and appends
the full detail — frame, both endpoints, GSD, altitude, metres — to
`audit/measurements.csv`. Re-measuring a clip replaces the score-sheet value
(the old one is printed) but never removes anything from `measurements.csv`.

Frames come from OpenCV at native resolution, and GSD is recomputed per frame,
so stepping through a clip where the drone changes altitude keeps the metre
conversion correct.

**Zoom before clicking.** A 3840x2160 frame fit to the window is heavily scaled
down, so each click carries several px of error. Press `1` for 100%; at 2x and
above the view switches to nearest-neighbour so you are clicking true pixels.

The window is sized to your screen on startup. If it is larger than the desktop
macOS silently scales the whole window, which makes "100%" a lie and blurs click
precision — so the viewport is deliberately kept under that ceiling. Override
with `--viewport 1600x900` if you want a different size; the HUD `clicks/evt`
counter shows that mouse events are arriving.

## Telemetry — important

The DJI `.SRT` sidecars are **not** loose files. Whoever prepared this set ran the
clips through VLC 3.0.6, which muxed each sidecar into the MP4 as a `mov_text`
subtitle track. `audit_inventory.py` demuxes them back out to `audit/srt/`.

33 of 36 non-tracking clips carry telemetry, with 13 fields per frame:
`framecnt, difftime_ms, datetime, iso, shutter, fnum, ev, ct, color_md,
focal_len, latitude, longtitude, altitude`.

### Pixel -> metre conversion

DJI reports `focal_len` as the **35 mm-equivalent** focal length (`280` = 28.0 mm),
so it pairs with a 36 mm reference width, not the drone's physical sensor width:

```
GSD (cm/px) = 36.0 * altitude_m / (focal_len_equiv_mm * frame_width_px) * 100
```

Verified empirically: a surfboard in `20210910_SharkInsideLineUp_GreatInteraction`
at 59.95 m altitude measures 137 px -> 2.76 m, correct for a longboard/SUP.
Using the physical sensor width instead gives 1.01 m, which is impossible.

Caveats: assumes a nadir (straight-down) view, and DJI altitude is relative to the
**takeoff point** — if the drone launched from a bluff rather than the beach, the
true height above water is greater and all real-world sizes scale up with it.
Confirm launch elevation per session before trusting absolute lengths.

## Groups

`metadata.csv` has a `group` column:

- `raw` (25 clips) — field footage
- `good_quality` (11 clips) — curated subset
- `tracking_output` (18 clips) — **already-processed ML renders** with bounding
  boxes burned into the pixels; one is contrast-enhanced. Not raw footage, not
  usable as training data or for measurement. Exclude these.
