# shark — drone footage of white sharks near surfers

Measuring how sharks move around people in overhead drone video, from
hand-clicked positions rather than an automatic detector.

The core difficulty the whole repo is organised around: **a trajectory in pixel
coordinates is partly a record of what the drone pilot did.** The camera pans to
keep the animal in frame, so apparent motion mixes animal motion with camera
motion. `tools/stabilize.py` separates them. Everything else either produces the
annotations that feed it, or audits the footage they came from.

---

## Install

```bash
brew install ffmpeg                                    # ffmpeg + ffprobe
python3 -m pip install opencv-python numpy matplotlib pillow
```

Check the geometry before trusting any output — 19 unit tests, ~1 second:

```bash
python3 tools/stabilize.py --self-test
```

---

## Layout

```
data/originals/     35 source clips, 4K @ 29.97 fps          [not in git, 14 GB]
data/derived/       tracking renders from earlier work       [not in git, 2.6 GB]
extracted/          raw unzip of the Drive archives          [not in git, 17 GB]
original_zips/      the 10 split Drive zips                  [not in git, 17 GB]

annotations/        *_points.csv      hand-clicked positions  <- the irreplaceable part
                    *_stabilized.csv  same points, camera motion removed
summary/            per-track and per-video statistics, plus corpus_summary.csv
figures/            300 dpi plots from stabilize.py           [not in git, regenerable]
audit/              footage audit: metadata, telemetry, contact sheets, reports
audit/stabilize/    stabilization quality reports + per-frame-pair diagnostics
tools/              the scripts
```

`audit/README.md` documents the audit stage in its own right; this file covers
the repo as a whole.

---

## The pipeline, in order

Stages 1–2 are already done for this dataset. You will normally start at 3.

| # | stage | command |
|---|---|---|
| 1 | unpack the split Drive zips into one tree | `python3 tools/consolidate.py --dry-run` then without the flag |
| 2 | probe every clip, recover DJI telemetry, build the scoring template | `python3 tools/audit_inventory.py` |
| 3 | review sheets to pick which clips are worth annotating | `python3 tools/contact_sheets.py --only SharkSUP` |
| 4 | **click positions** — nose + tail per shark, centroid per board | `python3 tools/annotate.py "Copy of 20210909_SharkSUP.mp4"` |
| 5 | turn points into statistics | `python3 tools/tracks_to_summary.py --all annotations/*_points.csv` |
| 6 | **remove camera motion** | `python3 tools/stabilize.py <video> <points_csv>` |

Steps 4 and 6 are where the science is. The rest is bookkeeping.

### The one command you will run most

```bash
python3 tools/stabilize.py \
  "data/originals/20220209_NewFootage_Dr.Soto/Copy of 20210909_SharkSUP.mp4" \
  "annotations/Copy of 20210909_SharkSUP_points.csv"
```

Takes 20 s–2 min per clip (4K decode dominates). Writes:

- `annotations/<clip>_stabilized.csv` — original columns plus `x_stab`, `y_stab`,
  `model_used`, `inlier_ratio`, `stab_reliable`
- `figures/<clip>_{raw_vs_stabilized, camera_motion, drift, speed_…, divergence_…}.png`
- `audit/stabilize/<clip>_quality.md` — read this before trusting the numbers
- `audit/stabilize/<clip>_frame_pairs.csv` — one row per frame pair

Useful flags: `--ref-frame N` (mid-clip halves the worst chain length),
`--validate` (plant a known camera pan into this clip's real frames and check
the estimator recovers it), `--max-frames N` (quick smoke run), `--no-plots`.

---

## Tools

| script | what it does |
|---|---|
| `annotate.py` | Click trajectories. Sharks: nose then tail. Boards: one centroid, coarser interval. Writes original-pixel coordinates regardless of on-screen zoom. |
| `stabilize.py` | Estimate camera motion, separate it from animal motion. See below. |
| `tracks_to_summary.py` | Points → length, heading, turning, speed, divergence, gaps, closest approach. `--all` writes `summary/corpus_summary.csv`. |
| `audit_inventory.py` | ffprobe every clip; recover DJI telemetry into `audit/srt/`. |
| `contact_sheets.py` | One labeled 12-frame PNG per clip, with timestamps and altitude. |
| `grab_frame.py` | One frame at full native resolution, lossless. For hand-measuring. |
| `measure.py` | Click nose/tail on a still; length goes into `audit/clip_scores.csv`. |
| `consolidate.py` | Merge the split Drive zips. Opens the zips read-only. |
| `plot_length_by_date.py` | Apparent shark length by flight date. |

---

## Conventions that bite if you forget them

- **Coordinates are always original video pixels** (3840×2160), never screen or
  downscaled coordinates. Integer values are pixel centres.
- **fps is derived from the file, never hardcoded.** It is 29.97, not 30, and
  the 0.1% matters over 800 frames.
- **`L_ref` is the 95th percentile nose-tail chord, not the median.** Flexion
  shortens the chord and can never lengthen it, so only the upper tail
  approximates a straight body. Every scale-free number is normalised by it.
- **Three states are kept distinct** throughout: an observation, a confirmed
  absence (`not_visible`), and a frame never reached (no row). A gap is only
  reported when every frame inside it is a confirmed absence.
- **`REV` tracks** have nose/tail transposed over part of the track. Positions
  are fine; headings are not. `stabilize.py` auto-detects them from
  `corpus_summary.csv` and drops them from heading statistics only. Currently:
  `20210910_SharkSpeedingPastSurfers` shark 0.
- **Anonymous boards** carry `track_id = -1` and are excluded from per-track
  statistics, but are still masked during motion estimation.

---

## How stabilize.py works, in one page

1. **Detect features** (ORB, SIFT fallback) on frames downscaled to 960 px wide,
   then conjugate the transform back to full 4K: `M_full = S⁻¹ · M_small · S`.
   Getting that backwards corrupts everything silently, so it has its own tests.
2. **Mask moving things** before matching — circles around every annotated
   point, carried forward between sparse annotations and grown with age, plus a
   margin at the frame edges where wave motion and rolling shutter are worst.
   Without this the animals vote for their own motion.
3. **Fit the simplest model that works**: translation (2 DOF) → similarity (4) →
   affine (6) → homography (8). Escalate only if median inlier reprojection
   error exceeds ~2 px *and* there is 4× the next model's DOF in support *and*
   the richer model actually fits better. Open water is nearly featureless; an
   8-DOF model fit to few clustered features invents rotation that never
   happened.
4. **Chain** pairwise transforms into a map from every frame to a reference
   frame. A failed pair is recorded as FAILED, never silently replaced by
   identity, and every frame downstream of it stays unreliable.
5. **Quantify drift** rather than assuming it is small: chain forward over a
   window, then back using *independently estimated* backward fits, and measure
   how far a grid of test points fails to return.

### Global chain vs local chain

A *position* needs one common reference frame. A *speed* does not — it is a
difference over one 10-frame interval, so it needs a 10-link chain, not a
600-link one, and the reference frame cancels out.

| | global chain | local chain |
|---|---|---|
| used for | `x_stab`/`y_stab`, trajectory plots | speed, divergence |
| chain length | up to ~1270 pairs | 10 pairs |
| typical drift | 15–129 px | 1.8–7.2 px |

Speed and divergence numbers are reported on **both**, with local as the
headline. The gap between them is a direct readout of how far the long chain has
drifted. `stab_reliable` in the CSV is a *global*-chain judgement — do not use it
to filter speed work, because it is answering the harder question.

---

## Where things currently stand

7 clips, 9 tracks. **708 shark observations** (each a nose + tail pair) and
619 board centroids — 2035 clicks in total. Full table in
`audit/stabilize/corpus_stabilization.csv`.

**Control passed.** `20210615_SharkBetweenSurferSUP2`, scored as having no drone
motion, measured 10.6 px of net camera displacement over 27 s — 0.3% of frame
width — with 4911 keypoints per pair and zero failed pairs. Abundant features
*and* no motion, which are different things and are reported separately.

**The prediction — stabilized speeds higher, divergence lower — is supported but
not cleanly.** Speeds up in 5 of 9 tracks; divergence down in 6 of 8 with usable
headings. Translation dominates on every clip (92–100%), confirming the drone
mostly pans.

**The strongest result is one nobody predicted.** Physically impossible speeds
dropped from 6 raw intervals to 2. `SharkCloseToShoreSurfers3` had a raw maximum
of 12.9 BL/s and `HayleeErinShark4` 8.2 BL/s — no shark swims that fast. After
stabilization: 1.1 and 4.4, zero implausible intervals. That is a stronger
argument than a median ratio, because the artifacts can be independently proven
to be artifacts.

**Two honest counterexamples.** `SharkCloseToShoreSurfers3` got 19% *slower*
after correction, so "camera-following always subtracts from apparent motion"
does not hold universally — sometimes it adds. `20210728-shark-swimmer` got 12.9°
*worse* on divergence.

Best single figure for a talk: `HayleeErinShark4` — 1607 px of camera motion
removed, speed +6.7%, divergence 45.3° → 26.5°, 98% of frames reliable.

---

## Open issues

- **Altitude telemetry exists, and the analysis currently ignores it by
  choice.** All 7 annotated clips carry per-frame DJI altitude in
  `audit/srt/`, summarised in `audit/telemetry_summary.csv` with a derived
  ground-sample-distance. Nothing in `stabilize.py` or `tracks_to_summary.py`
  converts pixels to metres, by deliberate decision — but the data is there, and
  it is worth a second look for two reasons. First, altitude **varies within
  clips**: `20210909_SharkSUP` ranges 27.5–40.9 m, `HayleeErinShark4`
  42.6–55.1 m. A changing altitude means a changing pixel scale *within a
  single track*, which affects `L_ref` and every BL/s number, independent of
  whether anyone converts to metres. Second, it is a free external check on the
  vision: measured net scale on `SharkSUP` was 1.054, and the telemetry implies
  something considerably larger. Those should be reconciled before the altitude
  is either trusted or dismissed — DJI barometric altitude is drift-prone, so
  the disagreement does not automatically mean the vision is wrong.
- **`audit/clip_scores.csv` is still a blank template.** The `drone_motion`,
  water clarity, glare and sea-state scores used to design the stabilization
  runs live outside the repo. Worth writing down.
- **Long clips cannot be mapped into a single reference frame with confidence.**
  `SharkSUPClose (2)` is 42 s; only 24% of frames clear the global trust
  horizon. The local chain sidesteps this for rates, but trajectory plots of
  long clips are qualitative, not metric.
- **`20210909_SharkSUP` has the thinnest feature supply** (240 keypoints per
  pair, vs 5954 on the best clip) and 4 failed pairs. It is the clip where the
  method is least certain, and it is also the one scored as having the most
  camera motion.

---

## Not in git

Source video, archives, extracted trees, contact sheets, and `figures/` — about
51 GB. See `.gitignore`, which lists what is deliberately kept and why. To pin
one figure to a commit: `git add -f figures/<name>.png`.

Nothing in this repo modifies source videos or `*_points.csv`. Both are opened
read-only everywhere.
