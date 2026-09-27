#!/usr/bin/env python3
"""
tracks_to_summary.py - turn a points CSV from annotate.py into per-track and
per-video statistics.

Usage
-----
  python3 tools/tracks_to_summary.py <points_csv> [--fps 29.97002997]
                                     [--board-step 30] [--max-flexion 0.20]
                                     [--smooth 3] [--quiet]
  python3 tools/tracks_to_summary.py --all annotations/*.csv

Per (class, track_id), anonymous tracks (track_id = -1) excluded from per-track
stats:
  observation count, first/last frame, on-screen duration
  body length in px from the nose-tail distance: mean/median/min/max/std,
    with estimated observations EXCLUDED and counted separately
  heading in degrees per observation, plus cumulative turning
  gaps: runs of not_visible / none_visible bounded by two observations of the
    same track; a track ending is not a gap
  reference length, flexion, click-noise sigma, turning noise floor,
  speed in body lengths per second, body-heading vs velocity divergence,
  and closest approach to a board            (see "the chord problem" below)

Per video:
  board count per frame (crowd density), counting anonymous AND identified
    boards together: max, median, busiest frame, plus the anon/identified
    breakdown so the annotation convention used by the clip is visible
  total frames annotated, total none_visible frames, total forced advances
  clip-level median speed in body lengths/s and closest shark-board approach

Writes summary/<video_name>_summary.csv.  With --all, writes
summary/corpus_summary.csv instead and prints one row per shark track.

Three states are kept distinct throughout, because the difference between "I
looked and saw nothing" and "I never reached this frame" is the whole point of
the gap statistics:
  1. an observation          nose/tail or centroid rows
  2. a confirmed absence     not_visible / none_visible rows
  3. a frame never reached   no row at all
A gap is only reported as measured when every expected frame inside it is a
confirmed absence. Intervals containing unreached frames are reported
separately and never folded into the gap statistics.

THE CHORD PROBLEM
-----------------
"tail" was clicked at the tip of the upper caudal lobe, and on a curved shark
the annotator clicked the actual visible points rather than estimating where a
straightened body would be. The nose-tail distance is therefore a CHORD across
a curved body: flexion SHORTENS it and can never lengthen it. Every
length-derived statistic here is built around that asymmetry --

  * the reference length is the 95th percentile, not the median, because only
    the upper tail of the distribution approaches the straight-body length;
  * click noise is separated from flexion through successive differences,
    because flexion varies smoothly across frames and click error does not;
  * headings inherit a flexion-dependent bias that two points cannot resolve,
    so the median flexion index is printed next to every heading statistic.

NO ALTITUDE DATA EXISTS for this footage. Nothing here converts pixels to
metres and nothing here assumes a scale. Lengths are pixels; speeds are pixels
or body lengths per second.
"""
import argparse
import csv
import glob
import math
import os
import statistics
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WARNINGS = os.path.join(ROOT, "audit", "annotation_warnings.csv")
SUMMARY_DIR = os.path.join(ROOT, "summary")

# Minimum sample sizes. Below these a statistic prints "insufficient data"
# rather than a number that looks real.
MIN_N_LENGTH = 3          # length distribution / L_ref
MIN_N_LREF_SOLID = 5      # below this L_ref is reported but flagged as thin
MIN_N_DIFFS = 5           # successive differences for the sigma estimator
MIN_N_AUTOCORR = 4        # lag-1 autocorrelation
MIN_N_INTERVALS = 3       # speed, divergence

AUTOCORR_FLOOR = 0.30     # below this, flexion is not resolved at this rate
FLEXION_FLAG = 0.15       # "noticeably curved"
IMPLAUSIBLE_BL = 5.0      # body lengths / s that no shark actually cruises at
DIVERGENCE_FLAG = 45.0    # degrees
REVERSAL_FLAG = 135.0     # beyond this the body vector points backwards

# ---- divergence verdict thresholds ----
# "rotation" is a claim about a SYSTEMATIC bias: every interval of every track
# in the clip pushed the same way by the airframe yawing. It therefore requires
# directional consistency, not just a large angle. R in the 0.4-0.5 range is a
# scattered series, not a consistent bias, and must not be called rotation.
ROTATION_R_MIN = 0.60        # circular resultant of the forward intervals
ROTATION_MEAN_MIN = 15.0     # deg; mean signed divergence must be well off zero
ALIGNED_MEAN_MAX = 15.0      # deg; below this the body and the track agree

# Tail-beat: the tail is one of the two clicked points, so it swings side to
# side as the shark swims and the nose-tail vector oscillates about the true
# heading. That shows up as the signed divergence changing sign over and over.
TAILBEAT_LO_HZ = 0.5         # flips/s
TAILBEAT_HI_HZ = 2.0         # flips/s
TAILBEAT_MIN_AMP = 10.0      # deg; below this the swing is too small to matter

# Below this multiple of the click noise the per-interval displacement does not
# determine a direction, whatever the cause.
BELOW_RES_K = 4.0

TRACK_COLUMNS = [
    # ---- original columns, unchanged in name, position and meaning ----
    "scope", "video", "class", "track_id",
    "n_observations", "first_frame", "last_frame",
    "first_timestamp_s", "last_timestamp_s", "duration_s",
    "ended_at_frame",
    "length_px_mean", "length_px_median", "length_px_min", "length_px_max",
    "length_px_std", "length_n_used", "length_n_estimated_excluded",
    "heading_mean_deg", "cumulative_turning_deg", "headings_deg",
    "gap_count", "gap_durations_s", "gap_total_s",
    "intervals_with_unreached_frames",
    "metric", "value",
    # ---- 1. reference length ----
    "len_ref_p95_px", "len_ref_n", "len_median_over_ref",
    # ---- 3. flexion ----
    "flexion_median", "flexion_p90", "flexion_max", "flexion_frac_gt_0p15",
    "flex_excluded_n", "flex_kept_n",
    "len_flexfilt_median_px", "len_flexfilt_min_px", "len_flexfilt_max_px",
    "len_flexfilt_std_px",
    # ---- 2. sigma ----
    "sigma_px", "sigma_px_old_std_over_sqrt2", "sigma_n_diffs",
    "lag1_autocorr", "sigma_reliable",
    # ---- 4. turning ----
    "heading_sigma_deg", "diff_sigma_deg", "turning_noise_floor_per_obs_deg",
    "turning_pairs_used", "turning_raw_contig_deg", "turning_raw_per_obs_deg",
    "turning_ratio_obs_over_floor",
    "smooth_window", "turning_smoothed_contig_deg",
    "turning_smoothed_per_obs_deg",
    # ---- 5. speed ----
    "speed_px_s_median", "speed_px_s_mean", "speed_px_s_p90", "speed_px_s_max",
    "speed_bl_s_median", "speed_bl_s_mean", "speed_bl_s_p90", "speed_bl_s_max",
    "speed_intervals_used", "speed_intervals_skipped_gap",
    "speed_implausible_n", "speed_implausible_frames",
    # ---- 6. heading vs velocity ----
    "divergence_abs_median_deg", "divergence_abs_p90_deg",
    "divergence_frac_gt_45", "divergence_mean_signed_deg",
    "divergence_intervals_used", "divergence_intervals_skipped_small",
    "divergence_resultant_R", "divergence_frac_reversed",
    "divergence_reversed_frame_runs", "divergence_mean_signed_forward_deg",
    "divergence_resultant_R_forward", "divergence_verdict",
    # ---- 7. board proximity ----
    "board_prox_frames", "board_min_dist_px", "board_min_dist_bl",
    "board_min_dist_frame", "board_min_dist_timestamp_s",
    "board_median_dist_px", "board_median_dist_bl",
    # ---- 9. estimated-flag accounting ----
    "n_estimated", "pct_estimated",
    # ---- 10. divergence verdict evidence (appended; earlier columns keep
    #          their original names, positions and meanings) ----
    "divergence_sign_flips", "divergence_flip_span_s",
    "divergence_flips_per_s", "divergence_flips_per_s_white_noise",
    "divergence_sample_rate_hz",
    "divergence_median_disp_px", "divergence_disp_over_sigma",
    "divergence_below_resolution", "divergence_sign_conflict_clip",
]

CORPUS_COLUMNS = [
    "video", "class", "track_id", "n_observations", "duty_cycle",
    "len_ref_p95_px", "flexion_median", "sigma_px", "sigma_reliable",
    "speed_bl_s_median", "divergence_abs_median_deg",
    "turning_ratio_obs_over_floor", "gap_count", "gap_max_s",
    "board_min_dist_bl", "divergence_frac_reversed", "divergence_verdict",
    "divergence_mean_signed_forward_deg", "divergence_resultant_R_forward",
    "divergence_flips_per_s", "divergence_flips_per_s_white_noise",
    "divergence_disp_over_sigma", "divergence_sign_conflict_clip",
]


def die(msg, code=1):
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(code)

def _stem_from_input(path, video):
    """Output stem from the INPUT filename, so a dense pass never overwrites
    the sparse summary for the same video."""
    base = os.path.splitext(os.path.basename(path))[0]
    vstem = os.path.splitext(os.path.basename(video))[0]
    if base.endswith("_points"):
        return vstem
    if base.endswith("_points_dense"):
        return f"{vstem}_dense"
    return base

def fnum(x, nd=2):
    return "" if x is None else f"{x:.{nd}f}"


def show(x, nd=2, none="insufficient data"):
    """Format for the console: never print a bare NaN, say why instead."""
    return none if x is None else f"{x:.{nd}f}"


# --------------------------------------------------------------------------
# small statistics helpers -- all of them return None rather than raising or
# emitting NaN when there is not enough data.
def pct(vals, q):
    """Percentile with linear interpolation; q in [0, 1]."""
    if not vals:
        return None
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    i = (len(s) - 1) * q
    lo, hi = math.floor(i), math.ceil(i)
    if lo == hi:
        return s[int(i)]
    return s[lo] + (s[hi] - s[lo]) * (i - lo)


def med(vals):
    return statistics.median(vals) if vals else None


def mean(vals):
    return statistics.mean(vals) if vals else None


def sdev(vals):
    return statistics.stdev(vals) if len(vals) > 1 else None


def mad_sigma(vals):
    """Median absolute deviation rescaled to a Gaussian sigma."""
    if len(vals) < 2:
        return None
    m = statistics.median(vals)
    return 1.4826 * statistics.median([abs(v - m) for v in vals])


def lag1_autocorr(series, adjacent_pairs):
    """Lag-1 autocorrelation, using only genuinely adjacent sample pairs."""
    if len(series) < MIN_N_AUTOCORR or len(adjacent_pairs) < 2:
        return None
    m = statistics.mean(series)
    den = sum((v - m) ** 2 for v in series)
    if den <= 0:
        return None
    num = sum((a - m) * (b - m) for a, b in adjacent_pairs)
    return num / den


def wrap180(d):
    return (d + 180.0) % 360.0 - 180.0


def circ_mean(degs):
    """Mean direction from unit vectors. Never an arithmetic mean of degrees."""
    if not degs:
        return None
    sx = sum(math.cos(math.radians(d)) for d in degs)
    sy = sum(math.sin(math.radians(d)) for d in degs)
    if sx == 0.0 and sy == 0.0:
        return None
    return math.degrees(math.atan2(sy, sx))


def circ_R(degs):
    """Resultant length, 0..1. How concentrated the directions are, which is
    the only thing that says whether a circular mean means anything: a mean of
    0 degrees from a set split between 0 and 180 is an artefact, not a centre."""
    if not degs:
        return None
    sx = sum(math.cos(math.radians(d)) for d in degs)
    sy = sum(math.sin(math.radians(d)) for d in degs)
    return math.hypot(sx, sy) / len(degs)


def circ_smooth(degs, window):
    """Moving average over a heading series, averaging unit vectors."""
    if window <= 1 or len(degs) < 2:
        return list(degs)
    half = window // 2
    out = []
    for i in range(len(degs)):
        lo = max(0, i - half)
        hi = min(len(degs), i + half + 1)
        m = circ_mean(degs[lo:hi])
        out.append(degs[i] if m is None else m)
    return out


def cumulative_turning(degs):
    return sum(abs(wrap180(b - a)) for a, b in zip(degs, degs[1:]))


# --------------------------------------------------------------------------
class Obs:
    """One observation of one object on one frame, in original pixel space."""

    def __init__(self, frame, ts, cls, tid, estimated):
        self.frame = frame
        self.ts = ts
        self.cls = cls
        self.tid = tid
        self.estimated = estimated
        self.nose = None
        self.tail = None
        self.centroid = None

    @property
    def complete(self):
        if self.cls == "shark":
            return self.nose is not None and self.tail is not None
        return self.centroid is not None or self.nose is not None

    def length_px(self):
        if self.nose is None or self.tail is None:
            return None
        return math.dist(self.nose, self.tail)

    def heading_deg(self):
        """Tail -> nose, degrees CCW from image-right. 90 = toward image top."""
        if self.nose is None or self.tail is None:
            return None
        dx = self.nose[0] - self.tail[0]
        dy = self.nose[1] - self.tail[1]
        if dx == 0 and dy == 0:
            return None
        return math.degrees(math.atan2(-dy, dx))

    def point(self):
        if self.centroid is not None:
            return self.centroid
        if self.nose is not None and self.tail is not None:
            return ((self.nose[0] + self.tail[0]) / 2.0,
                    (self.nose[1] + self.tail[1]) / 2.0)
        return self.nose


def load(path):
    if not os.path.exists(path):
        die(f"no such file: {path}")
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        missing = {"frame_idx", "class", "track_id", "point_type"} - set(reader.fieldnames or [])
        if missing:
            die(f"{path} is missing column(s): {', '.join(sorted(missing))}")
        rows = list(reader)
    if not rows:
        die(f"{path} has no data rows")

    obs_list = []                              # every observation, in file order
    pending = {}                               # (frame, cls, tid) -> Obs awaiting a tail
    anon_boards = defaultdict(int)             # frame -> count of track_id < 0 boards
    ident_boards = defaultdict(int)            # frame -> count of track_id >= 0 boards
    not_visible = defaultdict(set)             # frame -> {(cls, tid)}
    none_visible = set()                       # frames
    track_end = {}                             # (cls, tid) -> first ending frame
    frames = set()
    videos = set()
    ts_of = {}
    n_estimated_rows = 0

    for r in rows:
        try:
            fi = int(r["frame_idx"])
        except (TypeError, ValueError):
            continue
        cls = (r.get("class") or "").strip()
        try:
            tid = int(r.get("track_id") or -1)
        except ValueError:
            tid = -1
        pt = (r.get("point_type") or "").strip()
        est = str(r.get("estimated", "")).strip().lower() in ("true", "1", "yes")
        if est:
            n_estimated_rows += 1
        try:
            ts = float(r["timestamp_s"])
        except (TypeError, ValueError, KeyError):
            ts = None
        xy = None
        if r.get("x") not in (None, "") and r.get("y") not in (None, ""):
            try:
                xy = (float(r["x"]), float(r["y"]))
            except ValueError:
                xy = None
        if r.get("video"):
            videos.add(r["video"])
        frames.add(fi)
        if ts is not None:
            ts_of.setdefault(fi, ts)

        if pt == "nose":
            o = Obs(fi, ts, cls, tid, est)
            o.nose = xy
            pending[(fi, cls, tid)] = o        # the tail row completes it
            obs_list.append(o)
        elif pt == "tail":
            o = pending.pop((fi, cls, tid), None)
            if o is not None and o.tail is None:
                o.tail = xy
                o.estimated = o.estimated or est
            else:                              # a tail with no nose: keep it,
                o = Obs(fi, ts, cls, tid, est)  # .complete will reject it
                o.tail = xy
                obs_list.append(o)
        elif pt == "centroid":
            o = Obs(fi, ts, cls, tid, est)
            o.centroid = xy
            obs_list.append(o)
            if cls == "board":
                # BUGFIX: crowd density used to count anonymous boards only, so
                # clips using the later identified-board convention reported
                # "max 0 per frame". Both conventions are counted now, and kept
                # separable so the convention used stays visible.
                if tid < 0:
                    anon_boards[fi] += 1
                else:
                    ident_boards[fi] += 1
        elif pt == "not_visible":
            not_visible[fi].add((cls, tid))
        elif pt == "none_visible":
            none_visible.add(fi)
        elif pt == "track_end":
            k = (cls, tid)
            track_end[k] = min(track_end.get(k, fi), fi)

    return {
        "rows": rows, "obs": obs_list, "anon_boards": anon_boards,
        "ident_boards": ident_boards,
        "not_visible": not_visible, "none_visible": none_visible,
        "track_end": track_end, "frames": sorted(frames), "ts_of": ts_of,
        "n_estimated_rows": n_estimated_rows,
        "video": sorted(videos)[0] if videos else os.path.basename(path),
    }


def infer_fps(data, override=None):
    if override:
        return override, "--fps override"
    ratios = [fi / ts for fi, ts in data["ts_of"].items() if fi > 0 and ts and ts > 0]
    if ratios:
        return statistics.median(ratios), "derived from frame_idx / timestamp_s"
    return 30.0, "fallback 30.0 (no usable timestamps)"


def infer_step(frames):
    """The annotation interval, from the spacing of annotated frames."""
    if len(frames) < 2:
        return None
    diffs = [b - a for a, b in zip(frames, frames[1:]) if b > a]
    return min(diffs) if diffs else None


def infer_board_step(data, override=None):
    """The interval on which boards were eligible to be annotated."""
    if override:
        return override, "--board-step override"
    bframes = sorted(f for f, n in data["anon_boards"].items() if n > 0)
    bframes += sorted(f for f, n in data["ident_boards"].items() if n > 0)
    bframes += sorted({o.frame for o in data["obs"] if o.cls == "board"})
    bframes = sorted(set(bframes))
    if not bframes:
        return None, "no board observations"
    g = 0
    for f in bframes:
        g = math.gcd(g, f)
    if g == 0:                      # every board row is on frame 0
        return None, "boards only on frame 0"
    return g, f"inferred from board frame indices (gcd = {g})"


def board_points_by_frame(data):
    """frame -> [(x, y), ...] for every annotated board, either convention."""
    out = defaultdict(list)
    for o in data["obs"]:
        if o.cls != "board":
            continue
        p = o.point()
        if p is not None:
            out[o.frame].append(p)
    return out


# --------------------------------------------------------------------------
def track_stats(cls, tid, obs_list, data, step, fps, args, boards_by_frame):
    obs_list = sorted(obs_list, key=lambda o: o.frame)
    obs_frames = [o.frame for o in obs_list]
    end_frame = data["track_end"].get((cls, tid))

    # The sampling interval this particular track was annotated on. Sharks and
    # boards run on different intervals, so the global step is only a fallback.
    own_diffs = [b - a for a, b in zip(obs_frames, obs_frames[1:]) if b > a]
    track_step = min(own_diffs) if own_diffs else (step or 1)

    lengths = [o.length_px() for o in obs_list
               if not o.estimated and o.length_px() is not None]
    n_excluded = sum(1 for o in obs_list if o.estimated and o.length_px() is not None)
    n_estimated = sum(1 for o in obs_list if o.estimated)
    pct_estimated = 100.0 * n_estimated / len(obs_list) if obs_list else None

    headings = [(o.frame, o.heading_deg()) for o in obs_list if o.heading_deg() is not None]
    turning = 0.0
    for (_, h1), (_, h2) in zip(headings, headings[1:]):
        turning += abs(wrap180(h2 - h1))
    mean_heading = circ_mean([h for _, h in headings])

    # ---- gaps ----
    annotated = set(data["frames"])
    gaps, unreached_intervals = [], 0
    for f_prev, f_next in zip(obs_frames, obs_frames[1:]):
        if f_next - f_prev <= (step or 1):
            continue                                   # consecutive, no gap
        between = [f for f in data["frames"] if f_prev < f < f_next]
        expected = (list(range(f_prev + step, f_next, step)) if step else between)
        reached_all = all(f in annotated for f in expected)
        confirmed = [f for f in between
                     if f in data["none_visible"] or (cls, tid) in data["not_visible"].get(f, ())]
        if not reached_all or len(confirmed) != len(between) or not between:
            # some frame in here was never reached, or was annotated without
            # saying anything about this track -- not a measured absence
            unreached_intervals += 1
            continue
        t_prev = data["ts_of"].get(f_prev, f_prev / fps)
        t_next = data["ts_of"].get(f_next, f_next / fps)
        gaps.append({"from_frame": f_prev, "to_frame": f_next,
                     "duration_s": t_next - t_prev, "absent_frames": len(between)})

    first, last = obs_list[0], obs_list[-1]
    t0 = data["ts_of"].get(first.frame, first.frame / fps)
    t1 = data["ts_of"].get(last.frame, last.frame / fps)

    expected_obs = ((last.frame - first.frame) // track_step) + 1 if track_step else None
    duty_cycle = (len(obs_list) / expected_obs) if expected_obs else None

    s = {
        "cls": cls, "tid": tid, "n": len(obs_list),
        "first_frame": first.frame, "last_frame": last.frame,
        "t0": t0, "t1": t1, "duration": t1 - t0,
        "end_frame": end_frame, "track_step": track_step,
        "duty_cycle": duty_cycle,
        "lengths": lengths, "n_excluded": n_excluded,
        "n_estimated": n_estimated, "pct_estimated": pct_estimated,
        "headings": headings, "mean_heading": mean_heading, "turning": turning,
        "gaps": gaps, "unreached_intervals": unreached_intervals,
        "obs": obs_list,
    }
    s.update(length_and_flexion(obs_list, track_step, args))
    s.update(turning_stats(obs_list, s, args))
    s.update(kinematics(obs_list, s, fps, args))
    s.update(divergence_diagnosis(s, args))
    s.update(board_proximity(obs_list, s, data, boards_by_frame, fps))
    return s


# ---- 1, 2, 3: reference length, click noise, flexion -----------------------
def length_and_flexion(obs_list, track_step, args):
    """L_ref from the upper tail of the chord distribution, sigma from the
    frame-to-frame differences, and the flexion index built on both."""
    series = [(o.frame, o.length_px()) for o in obs_list
              if not o.estimated and o.length_px() is not None]
    L = [v for _, v in series]

    out = {
        "L": L, "L_ref": None, "L_ref_n": len(L), "L_ref_thin": False,
        "len_median_over_ref": None,
        "flexions": [], "flex_med": None, "flex_p90": None, "flex_max": None,
        "flex_frac_gt": None, "flex_excluded": 0, "flex_kept": 0,
        "Lf": [], "sigma_px": None, "sigma_old": None, "sigma_n_diffs": 0,
        "lag1": None, "sigma_reliable": None,
    }
    if len(L) < MIN_N_LENGTH:
        return out

    # L_ref: the 95th percentile, not the median and not the max. Flexion only
    # truncates the chord downward, so the upper tail is the straight body; the
    # max alone would let one overshooting click set the scale for the track.
    out["L_ref"] = pct(L, 0.95)
    out["L_ref_thin"] = len(L) < MIN_N_LREF_SOLID
    if out["L_ref"] and out["L_ref"] > 0:
        out["len_median_over_ref"] = statistics.median(L) / out["L_ref"]

        flex = [(f, 1.0 - v / out["L_ref"]) for f, v in series]
        vals = [x for _, x in flex]
        out["flexions"] = flex
        out["flex_med"] = med(vals)
        out["flex_p90"] = pct(vals, 0.90)
        out["flex_max"] = max(vals)
        out["flex_frac_gt"] = sum(1 for x in vals if x > FLEXION_FLAG) / len(vals)
        keep = [v for (f, v), (_, x) in zip(series, flex) if x <= args.max_flexion]
        out["Lf"] = keep
        out["flex_kept"] = len(keep)
        out["flex_excluded"] = len(vals) - len(keep)

    # sigma: the old estimator, std(L)/sqrt(2), attributes the whole spread of
    # L to click error. Most of that spread is real flexion, so it comes out far
    # too large. Flexion varies smoothly frame to frame and click noise does
    # not, so the successive differences are dominated by the noise instead.
    out["sigma_old"] = (sdev(L) / math.sqrt(2)) if len(L) > 1 else None

    adjacent = [(a, b) for (fa, a), (fb, b) in zip(series, series[1:])
                if fb - fa == track_step]          # never difference across a gap
    d = [b - a for a, b in adjacent]
    out["sigma_n_diffs"] = len(d)
    if len(d) >= MIN_N_DIFFS:
        spread = mad_sigma(d)
        if spread is not None:
            out["sigma_px"] = spread / 2.0         # d is a difference of two clicks

    # Validity check. The separation only works if flexion is slow relative to
    # the sampling rate. At step 10 and ~30 fps we sample at ~3 Hz, so a tail
    # beat near or above ~1.5 Hz aliases and successive L values stop being
    # correlated -- at which point the differences carry flexion too and sigma
    # is meaningless. A low lag-1 autocorrelation is exactly that condition.
    out["lag1"] = lag1_autocorr(L, adjacent)
    if out["sigma_px"] is not None and out["lag1"] is not None:
        out["sigma_reliable"] = out["lag1"] >= AUTOCORR_FLOOR
    return out


# ---- 4: turning against its own noise floor --------------------------------
def turning_stats(obs_list, s, args):
    """Raw and circularly-smoothed turning, and the floor below which turning
    is just two clicks jittering."""
    out = {
        "heading_sigma_deg": None, "diff_sigma_deg": None, "noise_floor": None,
        "turn_pairs": 0, "turn_raw": None, "turn_raw_per_obs": None,
        "turn_ratio": None, "turn_smoothed": None, "turn_smoothed_per_obs": None,
        "smooth_window": args.smooth,
    }
    sigma, L_ref = s["sigma_px"], s["L_ref"]
    if sigma is not None and L_ref and L_ref > 0:
        # one heading from two independently jittered clicks
        out["heading_sigma_deg"] = math.sqrt(2) * math.degrees(math.atan(sigma / L_ref))
        # a turning increment differences two independent headings
        out["diff_sigma_deg"] = math.sqrt(2) * out["heading_sigma_deg"]
        # E|X| for a zero-mean Gaussian
        out["noise_floor"] = out["diff_sigma_deg"] * math.sqrt(2.0 / math.pi)

    # Segment the heading series at gaps: turning is only accumulated between
    # genuinely consecutive samples, never across an interval the shark was
    # missing from.
    step = s["track_step"]
    segments, cur = [], []
    for i, (f, h) in enumerate(s["headings"]):
        if cur and f - cur[-1][0] != step:
            segments.append(cur)
            cur = []
        cur.append((f, h))
    if cur:
        segments.append(cur)

    pairs = sum(max(0, len(seg) - 1) for seg in segments)
    out["turn_pairs"] = pairs
    if pairs:
        raw = sum(cumulative_turning([h for _, h in seg]) for seg in segments)
        sm = sum(cumulative_turning(circ_smooth([h for _, h in seg], args.smooth))
                 for seg in segments)
        out["turn_raw"] = raw
        out["turn_smoothed"] = sm
        out["turn_raw_per_obs"] = raw / pairs
        out["turn_smoothed_per_obs"] = sm / pairs
        if out["noise_floor"] and out["noise_floor"] > 0:
            out["turn_ratio"] = out["turn_raw_per_obs"] / out["noise_floor"]
    return out


# ---- 5, 6: speed and heading-vs-velocity divergence ------------------------
def kinematics(obs_list, s, fps, args):
    """Centroid speed in px/s and body lengths/s, and the angle between where
    the body points and where it actually went. Gaps are skipped, never
    interpolated across."""
    out = {
        "v_px": [], "v_bl": [], "v_used": 0, "v_skipped_gap": 0,
        "v_implausible": [], "disp": [], "disp_med": None,
        "div_abs": [], "div_signed": [], "div_used": 0, "div_skipped_small": 0,
        "div_pairs": [],
    }
    step, L_ref, sigma = s["track_step"], s["L_ref"], s["sigma_px"]
    pairs = list(zip(obs_list, obs_list[1:]))
    for a, b in pairs:
        if b.frame - a.frame != step:
            out["v_skipped_gap"] += 1
            continue
        pa, pb = a.point(), b.point()
        if pa is None or pb is None:
            continue
        dt = (b.frame - a.frame) / fps
        if dt <= 0:
            continue
        dx, dy = pb[0] - pa[0], pb[1] - pa[1]
        dist = math.hypot(dx, dy)
        v_px = dist / dt
        out["v_px"].append(v_px)
        out["disp"].append(dist)
        out["v_used"] += 1
        if L_ref and L_ref > 0:
            v_bl = v_px / L_ref
            out["v_bl"].append(v_bl)
            if v_bl > IMPLAUSIBLE_BL:
                out["v_implausible"].append((a.frame, b.frame, v_bl))

        # divergence: below one sigma of click noise the displacement direction
        # is undefined, so those intervals are dropped rather than contributing
        # a random angle.
        if sigma is not None and dist < sigma:
            out["div_skipped_small"] += 1
            continue
        ha, hb = a.heading_deg(), b.heading_deg()
        if ha is None or hb is None or (dx == 0 and dy == 0):
            continue
        body = circ_mean([ha, hb])               # the interval's body heading
        vel = math.degrees(math.atan2(-dy, dx))  # same convention as heading_deg
        if body is None:
            continue
        dv = wrap180(vel - body)
        out["div_signed"].append(dv)
        out["div_abs"].append(abs(dv))
        out["div_pairs"].append((a.frame, b.frame, dv))
        out["div_used"] += 1
    out.update(sign_flip_rate(out["div_pairs"], fps))
    out["disp_med"] = med(out["disp"])
    return out


def sign_flip_rate(pairs, fps):
    """How often the signed divergence changes sign, per second.

    Only adjacent intervals are compared -- a gap means the two sides of it are
    not consecutive in time and a sign change across it says nothing. The time
    base is the span actually covered by those adjacent pairs, not the track
    duration, so gaps do not dilute the rate.

    White noise is the thing to beat: if the sign were random each interval it
    would flip half the time, giving 0.5 * sampling_rate flips/s. A measured
    rate near that number is not evidence of an oscillation. It is reported
    alongside so the two can never be confused."""
    out = {"div_flips": 0, "div_flip_span_s": 0.0, "div_flips_hz": None,
           "div_flips_hz_white": None, "div_sample_hz": None}
    if len(pairs) < 2 or not fps:
        return out
    flips, span, dts = 0, 0.0, []
    for (fa, fb, da), (fc, fd, db) in zip(pairs, pairs[1:]):
        if fb != fc:
            continue                       # a gap sits between them
        dt = (fd - fc) / fps
        span += dt
        dts.append(dt)
        if (da >= 0) != (db >= 0):
            flips += 1
    out["div_flips"] = flips
    out["div_flip_span_s"] = span
    if span > 0:
        out["div_flips_hz"] = flips / span
    dt_med = med(dts)
    if dt_med and dt_med > 0:
        out["div_sample_hz"] = 1.0 / dt_med
        out["div_flips_hz_white"] = 0.5 / dt_med
    return out


def divergence_diagnosis(s, args=None):
    """Measure the divergence series. The verdict itself is NOT decided here --
    see assign_divergence_verdict, which needs clip-level context this function
    does not have.

    A near-180 degree divergence is not noise and not rotation -- it means the
    shark was annotated back to front over that stretch, so the body vector
    points at where it came from. Those intervals also poison the circular
    mean: averaged with the well-behaved ones they pull the mean direction
    somewhere neither cluster occupies. So they are counted, located and
    excluded before anything else is asked."""
    out = {"div_R": None, "div_frac_rev": None, "div_rev_runs": [],
           "div_mean_fwd": None, "div_R_fwd": None, "div_n_fwd": 0,
           "div_verdict": None, "div_sign_conflict": False,
           "div_disp_over_sigma": None, "div_below_res": False,
           "div_sigma_k": BELOW_RES_K}
    sig = s["div_signed"]

    # resolution gate: this is about the displacement, not the angles, so it is
    # computed even when no interval survived to produce an angle.
    k = getattr(args, "sigma_k", None) or BELOW_RES_K
    dm, sg = s.get("disp_med"), s.get("sigma_px")
    if dm is not None and sg:
        out["div_disp_over_sigma"] = dm / sg
        out["div_below_res"] = dm < k * sg
    out["div_sigma_k"] = k

    if not sig:
        return out
    out["div_R"] = circ_R(sig)
    rev = [p for p in s["div_pairs"] if abs(p[2]) > REVERSAL_FLAG]
    out["div_frac_rev"] = len(rev) / len(sig)
    fwd = [p[2] for p in s["div_pairs"] if abs(p[2]) <= REVERSAL_FLAG]
    out["div_n_fwd"] = len(fwd)
    out["div_mean_fwd"] = circ_mean(fwd)
    out["div_R_fwd"] = circ_R(fwd)

    # contiguous runs of reversed intervals, as frame ranges to go and look at
    runs = []
    for fa, fb, _ in rev:
        if runs and runs[-1][1] == fa:
            runs[-1][1] = fb
        else:
            runs.append([fa, fb])
    out["div_rev_runs"] = [tuple(r) for r in runs]
    return out


def clip_sign_conflict(sharks):
    """Camera rotation is a property of the CAMERA, so within one clip it has
    to push every track the same way. If two sharks filmed by the same airframe
    over the same seconds diverge in opposite directions, no single-camera
    effect can produce that, and rotation is off the table for all of them.

    Returns the list of (track_id, mean) actually compared, or [] if fewer than
    two tracks had a usable mean."""
    means = []
    for s in sharks:
        m = s["div_mean_fwd"]
        if m is None:
            m = circ_mean(s["div_signed"])
        if m is not None and s["div_n_fwd"] >= MIN_N_INTERVALS:
            means.append((s["tid"], m))
    if len(means) < 2:
        return []
    signs = {m >= 0 for _, m in means}
    return means if len(signs) > 1 else []


def assign_divergence_verdict(s):
    """One of: aligned / tail-beat / rotation / reversed / below-resolution.

    Order matters. Resolution comes first because a direction built from a
    displacement barely larger than the click noise is undefined whatever the
    cause, so no behavioural label can be earned there. Reversals come next
    because they invalidate the angles rather than explain them. Only then do
    the two competing explanations get asked, and rotation is asked LAST and
    with the strictest gate, because it is the claim most easily faked by
    scatter."""
    n = len(s["div_signed"])
    if n < MIN_N_INTERVALS:
        s["div_verdict"] = "insufficient"
        return s
    if s["div_below_res"]:
        s["div_verdict"] = "below-resolution"
        return s
    if s["div_frac_rev"] is not None and s["div_frac_rev"] >= 0.25:
        s["div_verdict"] = "reversed"
        return s

    hz = s["div_flips_hz"]
    amp = med(s["div_abs"])
    if (hz is not None and TAILBEAT_LO_HZ <= hz <= TAILBEAT_HI_HZ
            and amp is not None and amp >= TAILBEAT_MIN_AMP):
        s["div_verdict"] = "tail-beat"
        return s

    mf, rf = s["div_mean_fwd"], s["div_R_fwd"]
    if (rf is not None and rf >= ROTATION_R_MIN
            and mf is not None and abs(mf) >= ROTATION_MEAN_MIN
            and not s["div_sign_conflict"]):
        s["div_verdict"] = "rotation"
        return s
    if mf is not None and abs(mf) <= ALIGNED_MEAN_MAX:
        s["div_verdict"] = "aligned"
        return s
    s["div_verdict"] = "unexplained"
    return s


# ---- 7: shark to nearest board ---------------------------------------------
def board_proximity(obs_list, s, data, boards_by_frame, fps):
    """Only frames where a shark and at least one board were BOTH actually
    annotated. Board positions are never carried forward or interpolated."""
    out = {"prox": [], "prox_min": None, "prox_med_px": None,
           "prox_med_bl": None, "prox_frames": 0}
    if s["cls"] != "shark":
        return out
    dists = []
    for o in obs_list:
        pts = boards_by_frame.get(o.frame)
        if not pts:
            continue
        p = o.point()
        if p is None:
            continue
        d = min(math.dist(p, q) for q in pts)
        dists.append((d, o.frame, data["ts_of"].get(o.frame, o.frame / fps)))
    if not dists:
        return out
    out["prox"] = dists
    out["prox_frames"] = len(dists)
    d, f, t = min(dists, key=lambda x: x[0])
    L_ref = s["L_ref"]
    out["prox_min"] = {"px": d, "frame": f, "ts": t,
                       "bl": (d / L_ref) if L_ref and L_ref > 0 else None}
    out["prox_med_px"] = med([x[0] for x in dists])
    if L_ref and L_ref > 0:
        out["prox_med_bl"] = out["prox_med_px"] / L_ref
    return out


def forced_advances(video):
    if not os.path.exists(WARNINGS):
        return 0, []
    rows = []
    with open(WARNINGS, newline="") as fh:
        for r in csv.DictReader(fh):
            if (r.get("video") or "") == video:
                rows.append(r)
    return len(rows), rows


# --------------------------------------------------------------------------
def analyze(path, args):
    """Everything derivable from one points CSV, with no printing."""
    data = load(path)
    fps, fps_src = infer_fps(data, args.fps)
    step = infer_step(data["frames"])
    board_step, bs_src = infer_board_step(data, args.board_step)
    video = data["video"]
    boards_by_frame = board_points_by_frame(data)

    by_track = defaultdict(list)
    for o in data["obs"]:
        if o.tid >= 0 and o.complete:
            by_track[(o.cls, o.tid)].append(o)

    stats = [track_stats(cls, tid, obs, data, step, fps, args, boards_by_frame)
             for (cls, tid), obs in sorted(by_track.items())]
    sharks = [s for s in stats if s["cls"] == "shark"]

    # ---- clip-level divergence context, then the verdicts ----
    # The verdict for a track depends on the other tracks in the same clip, so
    # it cannot be settled inside track_stats. Rotation is vetoed for the whole
    # clip when two sharks under one camera disagree in sign.
    conflict = clip_sign_conflict(sharks)
    for s in sharks:
        s["div_sign_conflict"] = bool(conflict)
        s["div_conflict_means"] = conflict
    for s in stats:
        assign_divergence_verdict(s)

    # ---- crowd density, both board conventions together ----
    board_frames = [f for f in data["frames"] if f % board_step == 0] if board_step else []
    density = [len(boards_by_frame.get(f, ())) for f in board_frames]
    anon_density = [data["anon_boards"].get(f, 0) for f in board_frames]
    busiest_frame = (board_frames[max(range(len(density)), key=lambda i: density[i])]
                     if density else None)
    n_anon = sum(data["anon_boards"].values())
    n_ident = sum(data["ident_boards"].values())
    if n_anon and n_ident:
        convention = "mixed (anonymous and identified boards both present)"
    elif n_ident:
        convention = "identified (track_id 0,1,2...)"
    elif n_anon:
        convention = "anonymous (track_id = -1)"
    else:
        convention = "no boards annotated"
    thin_boards = [s for s in stats if s["cls"] == "board" and s["n"] < 3]

    # ---- clip aggregates ----
    pooled_bl = [v for s in sharks for v in s["v_bl"] if v <= IMPLAUSIBLE_BL]
    clip_v_bl = med(pooled_bl)
    approaches = [(s["prox_min"]["px"], s) for s in sharks if s["prox_min"]]
    clip_closest = min(approaches, key=lambda x: x[0])[1] if approaches else None
    prox_frames_total = sum(s["prox_frames"] for s in sharks)

    n_forced, forced_rows = forced_advances(video)

    return {
        "path": path, "data": data, "video": video,
        "stem": _stem_from_input(path, video),
        "fps": fps, "fps_src": fps_src, "step": step,
        "board_step": board_step, "bs_src": bs_src,
        "stats": stats, "sharks": sharks,
        "board_frames": board_frames, "density": density,
        "anon_density": anon_density, "busiest_frame": busiest_frame,
        "n_anon": n_anon, "n_ident": n_ident, "convention": convention,
        "thin_boards": thin_boards,
        "clip_v_bl": clip_v_bl, "pooled_bl_n": len(pooled_bl),
        "clip_closest": clip_closest, "prox_frames_total": prox_frames_total,
        "n_forced": n_forced, "forced_rows": forced_rows,
        "args": args,
    }


# --------------------------------------------------------------------------
def write_summary_csv(res):
    data, fps, video = res["data"], res["fps"], res["video"]
    os.makedirs(SUMMARY_DIR, exist_ok=True)
    out_path = os.path.join(SUMMARY_DIR, f"{res['stem']}_summary.csv")
    with open(out_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=TRACK_COLUMNS)
        w.writeheader()
        for s in res["stats"]:
            L, Lf = s["lengths"], s["Lf"]
            pm = s["prox_min"] or {}
            w.writerow({
                "scope": "track", "video": video, "class": s["cls"], "track_id": s["tid"],
                "n_observations": s["n"],
                "first_frame": s["first_frame"], "last_frame": s["last_frame"],
                "first_timestamp_s": fnum(s["t0"], 6), "last_timestamp_s": fnum(s["t1"], 6),
                "duration_s": fnum(s["duration"], 3),
                "ended_at_frame": s["end_frame"] if s["end_frame"] is not None else "",
                "length_px_mean": fnum(mean(L)),
                "length_px_median": fnum(med(L)),
                "length_px_min": fnum(min(L)) if L else "",
                "length_px_max": fnum(max(L)) if L else "",
                "length_px_std": fnum(sdev(L)),
                "length_n_used": len(L),
                "length_n_estimated_excluded": s["n_excluded"],
                "heading_mean_deg": fnum(s["mean_heading"], 1),
                "cumulative_turning_deg": fnum(s["turning"], 1),
                "headings_deg": ";".join(f"{h:.1f}" for _, h in s["headings"]),
                "gap_count": len(s["gaps"]),
                "gap_durations_s": ";".join(f"{g['duration_s']:.3f}" for g in s["gaps"]),
                "gap_total_s": fnum(sum(g["duration_s"] for g in s["gaps"]), 3),
                "intervals_with_unreached_frames": s["unreached_intervals"],
                "metric": "", "value": "",
                # 1
                "len_ref_p95_px": fnum(s["L_ref"]),
                "len_ref_n": s["L_ref_n"],
                "len_median_over_ref": fnum(s["len_median_over_ref"], 4),
                # 3
                "flexion_median": fnum(s["flex_med"], 4),
                "flexion_p90": fnum(s["flex_p90"], 4),
                "flexion_max": fnum(s["flex_max"], 4),
                "flexion_frac_gt_0p15": fnum(s["flex_frac_gt"], 4),
                "flex_excluded_n": s["flex_excluded"],
                "flex_kept_n": s["flex_kept"],
                "len_flexfilt_median_px": fnum(med(Lf)),
                "len_flexfilt_min_px": fnum(min(Lf)) if Lf else "",
                "len_flexfilt_max_px": fnum(max(Lf)) if Lf else "",
                "len_flexfilt_std_px": fnum(sdev(Lf)),
                # 2
                "sigma_px": fnum(s["sigma_px"], 3),
                "sigma_px_old_std_over_sqrt2": fnum(s["sigma_old"], 3),
                "sigma_n_diffs": s["sigma_n_diffs"],
                "lag1_autocorr": fnum(s["lag1"], 4),
                "sigma_reliable": ("" if s["sigma_reliable"] is None
                                   else str(bool(s["sigma_reliable"]))),
                # 4
                "heading_sigma_deg": fnum(s["heading_sigma_deg"], 3),
                "diff_sigma_deg": fnum(s["diff_sigma_deg"], 3),
                "turning_noise_floor_per_obs_deg": fnum(s["noise_floor"], 3),
                "turning_pairs_used": s["turn_pairs"],
                "turning_raw_contig_deg": fnum(s["turn_raw"], 1),
                "turning_raw_per_obs_deg": fnum(s["turn_raw_per_obs"], 2),
                "turning_ratio_obs_over_floor": fnum(s["turn_ratio"], 2),
                "smooth_window": s["smooth_window"],
                "turning_smoothed_contig_deg": fnum(s["turn_smoothed"], 1),
                "turning_smoothed_per_obs_deg": fnum(s["turn_smoothed_per_obs"], 2),
                # 5
                "speed_px_s_median": fnum(med(s["v_px"]), 1),
                "speed_px_s_mean": fnum(mean(s["v_px"]), 1),
                "speed_px_s_p90": fnum(pct(s["v_px"], 0.90), 1),
                "speed_px_s_max": fnum(max(s["v_px"]) if s["v_px"] else None, 1),
                "speed_bl_s_median": fnum(med(s["v_bl"]), 3),
                "speed_bl_s_mean": fnum(mean(s["v_bl"]), 3),
                "speed_bl_s_p90": fnum(pct(s["v_bl"], 0.90), 3),
                "speed_bl_s_max": fnum(max(s["v_bl"]) if s["v_bl"] else None, 3),
                "speed_intervals_used": s["v_used"],
                "speed_intervals_skipped_gap": s["v_skipped_gap"],
                "speed_implausible_n": len(s["v_implausible"]),
                "speed_implausible_frames": ";".join(
                    f"{a}->{b}" for a, b, _ in s["v_implausible"]),
                # 6
                "divergence_abs_median_deg": fnum(med(s["div_abs"]), 1),
                "divergence_abs_p90_deg": fnum(pct(s["div_abs"], 0.90), 1),
                "divergence_frac_gt_45": fnum(
                    (sum(1 for x in s["div_abs"] if x > DIVERGENCE_FLAG) / len(s["div_abs"]))
                    if s["div_abs"] else None, 4),
                "divergence_mean_signed_deg": fnum(circ_mean(s["div_signed"]), 1),
                "divergence_intervals_used": s["div_used"],
                "divergence_intervals_skipped_small": s["div_skipped_small"],
                "divergence_resultant_R": fnum(s["div_R"], 4),
                "divergence_frac_reversed": fnum(s["div_frac_rev"], 4),
                "divergence_reversed_frame_runs": ";".join(
                    f"{a}-{b}" for a, b in s["div_rev_runs"]),
                "divergence_mean_signed_forward_deg": fnum(s["div_mean_fwd"], 1),
                "divergence_resultant_R_forward": fnum(s["div_R_fwd"], 4),
                "divergence_verdict": s["div_verdict"] or "",
                # 7
                "board_prox_frames": s["prox_frames"],
                "board_min_dist_px": fnum(pm.get("px"), 1),
                "board_min_dist_bl": fnum(pm.get("bl"), 3),
                "board_min_dist_frame": pm.get("frame", ""),
                "board_min_dist_timestamp_s": fnum(pm.get("ts"), 3),
                "board_median_dist_px": fnum(s["prox_med_px"], 1),
                "board_median_dist_bl": fnum(s["prox_med_bl"], 3),
                # 9
                "n_estimated": s["n_estimated"],
                "pct_estimated": fnum(s["pct_estimated"], 1),
                # 10
                "divergence_sign_flips": s["div_flips"],
                "divergence_flip_span_s": fnum(s["div_flip_span_s"], 2),
                "divergence_flips_per_s": fnum(s["div_flips_hz"], 3),
                "divergence_flips_per_s_white_noise": fnum(
                    s["div_flips_hz_white"], 3),
                "divergence_sample_rate_hz": fnum(s["div_sample_hz"], 3),
                "divergence_median_disp_px": fnum(s["disp_med"], 2),
                "divergence_disp_over_sigma": fnum(s["div_disp_over_sigma"], 2),
                "divergence_below_resolution": str(bool(s["div_below_res"])),
                "divergence_sign_conflict_clip": str(
                    bool(s["div_sign_conflict"])),
            })

        def vrow(metric, value):
            w.writerow({"scope": "video", "video": video, "class": "", "track_id": "",
                        "metric": metric, "value": value})

        density, board_frames = res["density"], res["board_frames"]
        anon_density = res["anon_density"]
        vrow("fps", f"{fps:.9f}")
        vrow("fps_source", res["fps_src"])
        vrow("annotation_step_frames", res["step"] if res["step"] else "")
        vrow("board_step_frames", res["board_step"] if res["board_step"] else "")
        vrow("total_frames_annotated", len(data["frames"]))
        vrow("total_none_visible_frames", len(data["none_visible"]))
        vrow("total_forced_advances", res["n_forced"])
        vrow("total_anonymous_board_points", res["n_anon"])
        vrow("anon_boards_per_frame_max", max(anon_density) if anon_density else "")
        vrow("anon_boards_per_frame_median",
             f"{statistics.median(anon_density):.1f}" if anon_density else "")
        vrow("anon_boards_busiest_frame",
             res["busiest_frame"] if res["busiest_frame"] is not None else "")
        vrow("anon_boards_busiest_timestamp_s",
             f"{data['ts_of'].get(res['busiest_frame'], (res['busiest_frame'] or 0) / fps):.3f}"
             if res["busiest_frame"] is not None else "")
        vrow("board_frames_scored", len(board_frames))
        vrow("identified_tracks", len(res["stats"]))
        # ---- 8: crowd density over ALL boards ----
        vrow("total_identified_board_points", res["n_ident"])
        vrow("total_board_points_all", res["n_anon"] + res["n_ident"])
        vrow("board_convention", res["convention"])
        vrow("boards_per_frame_max", max(density) if density else "")
        vrow("boards_per_frame_median",
             f"{statistics.median(density):.1f}" if density else "")
        vrow("boards_busiest_frame",
             res["busiest_frame"] if res["busiest_frame"] is not None else "")
        vrow("identified_board_tracks_under_3_obs",
             ";".join(str(s["tid"]) for s in res["thin_boards"]))
        # ---- 9 ----
        vrow("total_estimated_rows", data["n_estimated_rows"])
        vrow("estimated_flag_used", "False" if data["n_estimated_rows"] == 0 else "True")
        # ---- 5, 7 clip aggregates ----
        vrow("clip_median_speed_bl_s", fnum(res["clip_v_bl"], 3))
        vrow("clip_speed_intervals_pooled", res["pooled_bl_n"])
        cc = res["clip_closest"]
        vrow("clip_closest_approach_px", fnum(cc["prox_min"]["px"], 1) if cc else "")
        vrow("clip_closest_approach_bl", fnum(cc["prox_min"]["bl"], 3) if cc else "")
        vrow("clip_closest_approach_track", f"shark {cc['tid']}" if cc else "")
        vrow("clip_closest_approach_frame", cc["prox_min"]["frame"] if cc else "")
        vrow("clip_closest_approach_timestamp_s",
             fnum(cc["prox_min"]["ts"], 3) if cc else "")
        vrow("clip_shark_board_frames_qualified", res["prox_frames_total"])
        vrow("max_flexion_option", res["args"].max_flexion)
        vrow("smooth_window_option", res["args"].smooth)
        vrow("scale_note", "no altitude data; pixels are never converted to metres")
    return out_path


# --------------------------------------------------------------------------
W = 78
HEADING_BIAS_NOTE = (
    "note: on a curved shark the nose-tail chord bisects the curve instead of\n"
    "      following the swimming axis, so every heading below carries a\n"
    "      flexion-dependent bias that two points cannot resolve. The median\n"
    "      flexion index is printed with each heading statistic; no correction\n"
    "      is attempted.")


def print_report(res):
    data, fps, video = res["data"], res["fps"], res["video"]
    print("=" * W)
    print(f"{video}")
    ap_abs = os.path.abspath(res["path"])
    print(ap_abs[len(ROOT) + 1:] if ap_abs.startswith(ROOT + os.sep) else ap_abs)
    print("=" * W)
    print(f"fps                    {fps:.9f}  ({res['fps_src']})")
    print(f"annotation step        {res['step'] if res['step'] else '?'} frames")
    print(f"board step             {res['board_step'] if res['board_step'] else '?'}"
          f"  ({res['bs_src']})")
    print(f"frames annotated       {len(data['frames'])}  "
          f"(frames {data['frames'][0]} .. {data['frames'][-1]})")
    print(f"none_visible frames    {len(data['none_visible'])}")
    print(f"forced advances        {res['n_forced']}"
          + (f"   at frames {', '.join(r['frame_idx'] for r in res['forced_rows'][:12])}"
             if res["forced_rows"] else ""))
    print()

    if not res["stats"]:
        print("no identified tracks (every observation is anonymous)")
    for s in res["stats"]:
        L = s["lengths"]
        print("-" * W)
        print(f"{s['cls']} {s['tid']}")
        print(f"  observations         {s['n']}   frames {s['first_frame']}..{s['last_frame']}"
              f"   {s['t0']:.3f}s .. {s['t1']:.3f}s   on screen {s['duration']:.3f}s")
        if s["end_frame"] is not None:
            print(f"  track ended          frame {s['end_frame']} (left the scene for good)")
        if L:
            std = f"{statistics.stdev(L):.1f}" if len(L) > 1 else "n/a"
            print(f"  body length px       mean {statistics.mean(L):.1f}   "
                  f"median {statistics.median(L):.1f}   min {min(L):.1f}   "
                  f"max {max(L):.1f}   std {std}   (n={len(L)})")
        else:
            print("  body length px       none usable")
        if s["n_excluded"]:
            print(f"                       {s['n_excluded']} estimated observation(s) "
                  f"EXCLUDED from the length stats")
        if s["headings"]:
            hs = [f"{h:.0f}" for _, h in s["headings"]]
            shown = " ".join(hs[:14]) + (" ..." if len(hs) > 14 else "")
            print(f"  heading deg          {shown}")
            print(f"                       (0 = image right, 90 = image up, CCW positive)")
            if s["mean_heading"] is not None:
                print(f"  mean heading         {s['mean_heading']:.1f} deg")
            print(f"  cumulative turning   {s['turning']:.1f} deg")
        if s["gaps"]:
            print(f"  gaps                 {len(s['gaps'])}  "
                  f"(confirmed absence between two sightings)")
            for g in s["gaps"]:
                print(f"    frame {g['from_frame']} -> {g['to_frame']}   "
                      f"{g['duration_s']:.3f}s   "
                      f"{g['absent_frames']} frame(s) marked absent")
        else:
            print("  gaps                 0")
        if s["unreached_intervals"]:
            print(f"  NOT counted as gaps  {s['unreached_intervals']} interval(s) contain "
                  f"frames that were never annotated")
        if s["cls"] == "shark":
            print_shark_detail(s, res)

    print_boards(res)
    print_clip(res)


def print_shark_detail(s, res):
    a = res["args"]
    fm = "insufficient data"
    print()
    # ---- 1 ----
    print("  [1] reference length  (p95 of the nose-tail chord, not the median:")
    print("      flexion only shortens the chord, so the upper tail is the straight body)")
    if s["L_ref"] is None:
        print(f"      L_ref                {fm} (n={s['L_ref_n']}, need {MIN_N_LENGTH})")
    else:
        L = s["lengths"]
        print(f"      L_ref (p95)          {s['L_ref']:.1f} px   (n={s['L_ref_n']}"
              + ("  THIN SAMPLE" if s["L_ref_thin"] else "") + ")")
        print(f"      median               {statistics.median(L):.1f} px      "
              f"min {min(L):.1f}   max {max(L):.1f} px (diagnostic only)   "
              f"std {show(sdev(L), 1)}")
        print(f"      median / L_ref       {s['len_median_over_ref']:.3f}   "
              f"(typical flexion; 1.00 would mean a permanently straight body)")
        print(f"      max is reported as a diagnostic only and is never used as the scale.")
    # ---- 3 ----
    print("  [3] flexion index     1 - L / L_ref   (0 = straight)")
    if s["flex_med"] is None:
        print(f"      flexion              {fm}")
    else:
        print(f"      median {s['flex_med']:.3f}   p90 {s['flex_p90']:.3f}   "
              f"max {s['flex_max']:.3f}   "
              f"frac > {FLEXION_FLAG:.2f}: {s['flex_frac_gt']:.2f}")
        print(f"      --max-flexion {a.max_flexion:.2f}   excluded {s['flex_excluded']} "
              f"of {s['flex_excluded'] + s['flex_kept']} observation(s) from the "
              f"filtered length stats")
        if s["Lf"]:
            print(f"      filtered length px   median {statistics.median(s['Lf']):.1f}   "
                  f"min {min(s['Lf']):.1f}   max {max(s['Lf']):.1f}   "
                  f"std {show(sdev(s['Lf']), 1)}   (n={len(s['Lf'])})")
    # ---- 2 ----
    print("  [2] click noise sigma (from successive differences: flexion varies")
    print("      smoothly frame to frame, click error does not)")
    if s["sigma_px"] is None:
        print(f"      sigma_px             {fm} "
              f"(n_diffs={s['sigma_n_diffs']}, need {MIN_N_DIFFS})")
    else:
        print(f"      sigma_px             {s['sigma_px']:.2f} px   "
              f"(MAD of {s['sigma_n_diffs']} successive differences / 2)")
    print(f"      old estimator        {show(s['sigma_old'], 2, none='n/a')} px   "
          f"std(L)/sqrt(2), which counts real flexion as click error")
    if s["sigma_px"] and s["sigma_old"]:
        print(f"      inflation factor     {s['sigma_old'] / s['sigma_px']:.1f}x   "
              f"(how much flexion was inflating the old sigma)")
    print(f"      lag-1 autocorr of L  {show(s['lag1'], 3)}"
          f"   (needs >= {AUTOCORR_FLOOR:.1f} for sigma to mean anything)")
    if s["sigma_reliable"] is False:
        print(f"      *** WARNING: shark {s['tid']} -- lag-1 autocorrelation "
              f"{s['lag1']:.3f} < {AUTOCORR_FLOOR:.1f}.")
        print(f"          Flexion is NOT resolved at this sampling rate "
              f"(~{res['fps'] / s['track_step']:.2f} Hz, aliasing above "
              f"~{res['fps'] / s['track_step'] / 2:.2f} Hz tail beat).")
        print(f"          sigma_px above is UNRELIABLE, and so is every number "
              f"derived from it.")
    # ---- 4 ----
    print("  [4] turning vs its own noise floor")
    print(f"      median flexion       {show(s['flex_med'], 3)}   "
          f"(heading bias scales with this)")
    if s["noise_floor"] is None:
        print(f"      noise floor          {fm} (needs sigma_px and L_ref)")
    else:
        print(f"      heading sigma        {s['heading_sigma_deg']:.2f} deg   "
              f"diff sigma {s['diff_sigma_deg']:.2f} deg")
        print(f"      noise floor / obs    {s['noise_floor']:.2f} deg")
    if s["turn_raw_per_obs"] is None:
        print(f"      observed turning     {fm}")
    else:
        print(f"      observed turning     raw {s['turn_raw']:.1f} deg total   "
              f"{s['turn_raw_per_obs']:.2f} deg/obs   "
              f"({s['turn_pairs']} consecutive pair(s))")
        print(f"      smoothed (w={s['smooth_window']})      "
              f"{s['turn_smoothed']:.1f} deg total   "
              f"{s['turn_smoothed_per_obs']:.2f} deg/obs   "
              f"(circular moving average of the heading series)")
    if s["turn_ratio"] is not None:
        print(f"      observed / floor     {s['turn_ratio']:.2f}")
        if s["turn_ratio"] < 1.5:
            print(f"      *** this track's turning is INDISTINGUISHABLE FROM NOISE: "
                  f"the observed")
            print(f"          per-observation turning is {s['turn_ratio']:.2f}x the "
                  f"floor two jittering clicks")
            print(f"          would produce on their own. Do not read a "
                  f"behaviour into it.")
    # ---- 5 ----
    print("  [5] speed  (centroid = midpoint(nose, tail); gaps skipped, never "
          "interpolated)")
    if len(s["v_px"]) < MIN_N_INTERVALS:
        print(f"      speed                {fm} "
              f"({len(s['v_px'])} interval(s), need {MIN_N_INTERVALS})")
    else:
        print(f"      px/s                 median {med(s['v_px']):.1f}   "
              f"mean {mean(s['v_px']):.1f}   p90 {pct(s['v_px'], 0.9):.1f}   "
              f"max {max(s['v_px']):.1f}")
        if s["v_bl"]:
            print(f"      body lengths/s       median {med(s['v_bl']):.3f}   "
                  f"mean {mean(s['v_bl']):.3f}   p90 {pct(s['v_bl'], 0.9):.3f}   "
                  f"max {max(s['v_bl']):.3f}")
        else:
            print(f"      body lengths/s       {fm} (no L_ref)")
    print(f"      intervals used       {s['v_used']}   "
          f"skipped across gaps {s['v_skipped_gap']}")
    if s["v_implausible"]:
        print(f"      *** {len(s['v_implausible'])} interval(s) exceed "
              f"{IMPLAUSIBLE_BL:.0f} body lengths/s -- IMPLAUSIBLE for a swimming")
        print(f"          shark, so these are click errors or drone motion, "
              f"not behaviour:")
        for fa, fb, v in s["v_implausible"][:12]:
            print(f"            frames {fa} -> {fb}   {v:.2f} BL/s")
        if len(s["v_implausible"]) > 12:
            print(f"            ... and {len(s['v_implausible']) - 12} more")
    # ---- 6 ----
    print("  [6] body heading vs velocity heading")
    print(f"      median flexion       {show(s['flex_med'], 3)}   "
          f"(heading bias scales with this)")
    if len(s["div_abs"]) < MIN_N_INTERVALS:
        print(f"      divergence           {fm} "
              f"({len(s['div_abs'])} interval(s), need {MIN_N_INTERVALS})")
    else:
        frac = sum(1 for x in s["div_abs"] if x > DIVERGENCE_FLAG) / len(s["div_abs"])
        print(f"      |divergence|         median {med(s['div_abs']):.1f} deg   "
              f"p90 {pct(s['div_abs'], 0.9):.1f} deg   "
              f"frac > {DIVERGENCE_FLAG:.0f} deg: {frac:.2f}")
        ms = circ_mean(s["div_signed"])
        print(f"      mean signed          {show(ms, 1, none='n/a')} deg  "
              f"(circular mean, R={show(s['div_R'], 2, none='n/a')})")
        if s["div_frac_rev"]:
            print(f"      reversed intervals   {s['div_frac_rev']:.2f} of them exceed "
                  f"{REVERSAL_FLAG:.0f} deg (body points backwards)")
        if s["div_n_fwd"]:
            print(f"      excluding those      mean signed "
                  f"{show(s['div_mean_fwd'], 1, none='n/a')} deg   "
                  f"R={show(s['div_R_fwd'], 2, none='n/a')}   (n={s['div_n_fwd']})")
        print(f"      sign flips           {s['div_flips']} over "
              f"{s['div_flip_span_s']:.1f}s = "
              f"{show(s['div_flips_hz'], 2, none='n/a')} flips/s   "
              f"(white noise would give "
              f"{show(s['div_flips_hz_white'], 2, none='n/a')} flips/s at "
              f"{show(s['div_sample_hz'], 2, none='n/a')} Hz sampling)")
        if s["div_disp_over_sigma"] is not None:
            print(f"      displacement/sigma   median step "
                  f"{s['disp_med']:.1f} px = "
                  f"{s['div_disp_over_sigma']:.2f} x sigma_px "
                  f"(needs >= {s['div_sigma_k']:g}x to fix a direction)")
        if s["div_sign_conflict"]:
            print(f"      *** sign disagreement across tracks: camera rotation "
                  f"ruled out for this clip")
            print(f"          mean signed divergence by track: " + ",  ".join(
                f"shark {t}: {m:+.1f} deg" for t, m in s["div_conflict_means"]))
            print(f"          one camera cannot push two sharks in opposite "
                  f"directions over the same")
            print(f"          seconds, so no single-camera effect explains "
                  f"this and rotation is off")
            print(f"          the table for every track here.")
        v = s["div_verdict"]
        if v == "reversed":
            print(f"      *** {s['div_frac_rev'] * 100:.0f}% of intervals are near-180 "
                  f"REVERSALS. That is not noise and not")
            print(f"          drone rotation: over these stretches the nose and tail "
                  f"are swapped, so")
            print(f"          the body vector points at where the shark came from. "
                  f"Frame runs:")
            for a_, b_ in s["div_rev_runs"][:10]:
                print(f"            {a_} -> {b_}")
            if len(s["div_rev_runs"]) > 10:
                print(f"            ... and {len(s['div_rev_runs']) - 10} more run(s)")
            print(f"          The whole-track circular mean above is meaningless while "
                  f"this holds")
            print(f"          (it averages two opposed clusters); use the "
                  f"excluding-those line instead.")
        elif v == "below-resolution":
            print(f"      the median step is only "
                  f"{s['div_disp_over_sigma']:.2f} x the click noise, so the "
                  f"direction of travel")
            print(f"      is not resolved at this annotation rate. No verdict "
                  f"about the body-vs-track")
            print(f"      angle can be earned here, by rotation or by anything "
                  f"else.")
        elif v == "tail-beat":
            print(f"      the sign changes at {s['div_flips_hz']:.2f} flips/s, "
                  f"inside the {TAILBEAT_LO_HZ:.1f}-{TAILBEAT_HI_HZ:.1f} band "
                  f"expected")
            print(f"      of a tail-beat: the tail is one of the two clicked "
                  f"points and it swings side")
            print(f"      to side as the shark swims, so the nose-tail vector "
                  f"oscillates about the true")
            print(f"      heading instead of sitting off it. An oscillation "
                  f"about zero is not a bias.")
            if (s["div_flips_hz_white"] and
                    s["div_flips_hz"] >= 0.8 * s["div_flips_hz_white"]):
                print(f"      CAUTION: that rate is close to the "
                      f"{s['div_flips_hz_white']:.2f} flips/s white noise would "
                      f"produce, so")
                print(f"      independent click error is not excluded by the "
                      f"flip rate alone.")
        elif v == "rotation":
            print(f"      a consistent sign this large "
                  f"({s['div_mean_fwd']:+.1f} deg), with the directions this "
                  f"concentrated")
            print(f"      (R={s['div_R_fwd']:.2f} >= {ROTATION_R_MIN:.2f}), and "
                  f"no other track in the clip disagreeing in sign,")
            print(f"      points at systematic drone rotation: the body and the "
                  f"track disagree the")
            print(f"      same way on interval after interval.")
        elif v == "aligned":
            print(f"      body and velocity agree "
                  f"({s['div_mean_fwd']:+.1f} deg mean): no reversal, no "
                  f"oscillation in band,")
            print(f"      no consistent rotation offset.")
        elif v == "unexplained":
            print(f"      *** UNEXPLAINED: mean signed divergence is "
                  f"{s['div_mean_fwd']:+.1f} deg, too far from zero to call")
            print(f"          aligned, but it fails every available "
                  f"explanation: R={s['div_R_fwd']:.2f} is too")
            print(f"          scattered for rotation"
                  + (", and the clip has a sign disagreement"
                     if s["div_sign_conflict"] else "")
                  + f", and the flip rate")
            print(f"          {show(s['div_flips_hz'], 2, none='n/a')} flips/s "
                  f"is outside the tail-beat band. Something real is offsetting")
            print(f"          this track's heading and this tool does not "
                  f"identify it. Do not report")
            print(f"          a cause for this track without looking at the "
                  f"footage.")
    print(f"      intervals used       {s['div_used']}   skipped as too small "
          f"(displacement < sigma_px) {s['div_skipped_small']}")
    # ---- 7 ----
    print("  [7] closest approach to a board  (only frames where BOTH a shark and")
    print("      a board were annotated; board positions are never carried forward)")
    if not s["prox_min"]:
        print(f"      proximity            no frame has both a shark and a board")
    else:
        pm = s["prox_min"]
        nl = "n/a (no L_ref)"
        print(f"      minimum approach     {pm['px']:.1f} px   "
              f"{show(pm['bl'], 2, none=nl)} BL   at frame {pm['frame']} "
              f"({pm['ts']:.3f}s)")
        print(f"      median distance      {s['prox_med_px']:.1f} px   "
              f"{show(s['prox_med_bl'], 2, none=nl)} BL")
        print(f"      qualifying frames    {s['prox_frames']}")
    # ---- 9 ----
    print(f"  [9] estimated flag     {s['n_estimated']} of {s['n']} observation(s) "
          f"({show(s['pct_estimated'], 1)}%) marked estimated")
    if s["n_excluded"]:
        print(f"      {s['n_excluded']} of those carry a length and are excluded from "
              f"every length statistic above")
    else:
        print(f"      none of them are included in any length statistic above")


def print_boards(res):
    data, fps = res["data"], res["fps"]
    density, board_frames = res["density"], res["board_frames"]
    print("-" * W)
    print("boards (crowd density, ALL boards: anonymous and identified together)")
    print(f"  convention           {res['convention']}")
    print(f"  board points         {res['n_anon']} anonymous + {res['n_ident']} "
          f"identified = {res['n_anon'] + res['n_ident']} total")
    if density:
        print(f"  scored on {len(board_frames)} board frames (every {res['board_step']})")
        print(f"  max {max(density)} per frame   "
              f"median {statistics.median(density):.1f}")
        bf = res["busiest_frame"]
        print(f"  busiest frame {bf} at "
              f"{data['ts_of'].get(bf, bf / fps):.3f}s with {max(density)}")
        if res["anon_density"]:
            print(f"  (anonymous only, the old figure: max "
                  f"{max(res['anon_density'])} per frame)")
    else:
        print("  no board observations on any scored frame")
    if res["thin_boards"]:
        for s in res["thin_boards"]:
            print(f"  *** WARNING: identified board {s['tid']} has only {s['n']} "
                  f"observation(s) -- likely a stray click, not a tracked board")


def print_clip(res):
    data = res["data"]
    print("-" * W)
    print("clip aggregates")
    if res["clip_v_bl"] is None:
        print("  median speed         insufficient data")
    else:
        print(f"  median speed         {res['clip_v_bl']:.3f} BL/s across "
              f"{res['pooled_bl_n']} shark interval(s)")
        print(f"                       (intervals above {IMPLAUSIBLE_BL:.0f} BL/s "
              f"excluded as implausible)")
    cc = res["clip_closest"]
    if cc:
        pm = cc["prox_min"]
        print(f"  closest approach     {pm['px']:.1f} px   "
              f"{show(pm['bl'], 2, none='n/a (no L_ref)')} BL   "
              f"shark {cc['tid']} at frame {pm['frame']} ({pm['ts']:.3f}s)")
    else:
        print("  closest approach     no frame has both a shark and a board")
    print(f"  shark-board frames   {res['prox_frames_total']}")
    n_est = data["n_estimated_rows"]
    if n_est == 0:
        print("  estimated rows       ZERO in this video -- the estimated flag was "
              "never used here,")
        print("                       so no length statistic anywhere above lost an "
              "observation to it")
    else:
        print(f"  estimated rows       {n_est} row(s) carry estimated=True")
    print()
    print(HEADING_BIAS_NOTE)
    print("note: no altitude data exists for this footage. Nothing here converts")
    print("      pixels to metres and no scale is assumed anywhere.")


# --------------------------------------------------------------------------
def run_corpus(paths, args):
    results = []
    for p in paths:
        try:
            results.append(analyze(p, args))
        except SystemExit:
            print(f"skipped {p}", file=sys.stderr)
    if not results:
        die("no usable CSVs")

    rows = []
    for res in results:
        for s in res["sharks"]:
            gap_max = max((g["duration_s"] for g in s["gaps"]), default=None)
            pm = s["prox_min"] or {}
            rows.append({
                "video": res["stem"], "class": s["cls"], "track_id": s["tid"],
                "n_observations": s["n"],
                "duty_cycle": fnum(s["duty_cycle"], 3),
                "len_ref_p95_px": fnum(s["L_ref"], 1),
                "flexion_median": fnum(s["flex_med"], 3),
                "sigma_px": fnum(s["sigma_px"], 2),
                "sigma_reliable": ("" if s["sigma_reliable"] is None
                                   else str(bool(s["sigma_reliable"]))),
                "speed_bl_s_median": fnum(med(s["v_bl"]), 3),
                "divergence_abs_median_deg": fnum(med(s["div_abs"]), 1),
                "turning_ratio_obs_over_floor": fnum(s["turn_ratio"], 2),
                "gap_count": len(s["gaps"]),
                "gap_max_s": fnum(gap_max, 3),
                "board_min_dist_bl": fnum(pm.get("bl"), 2),
                "divergence_frac_reversed": fnum(s["div_frac_rev"], 3),
                "divergence_verdict": s["div_verdict"] or "",
                "divergence_mean_signed_forward_deg": fnum(s["div_mean_fwd"], 1),
                "divergence_resultant_R_forward": fnum(s["div_R_fwd"], 3),
                "divergence_flips_per_s": fnum(s["div_flips_hz"], 3),
                "divergence_flips_per_s_white_noise": fnum(
                    s["div_flips_hz_white"], 3),
                "divergence_disp_over_sigma": fnum(s["div_disp_over_sigma"], 2),
                "divergence_sign_conflict_clip": str(
                    bool(s["div_sign_conflict"])),
                "_s": s, "_res": res,
            })

    os.makedirs(SUMMARY_DIR, exist_ok=True)
    out_path = os.path.join(SUMMARY_DIR, "corpus_summary.csv")
    with open(out_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CORPUS_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in CORPUS_COLUMNS})

    # ---- table ----
    hdr = (f"{'video':<34}{'trk':>4}{'obs':>5}{'|div|':>7}{'mean':>8}"
           f"{'R_fwd':>7}{'flip/s':>8}{'wn/s':>7}{'d/sig':>7}"
           f"{'verdict':>18}{'why':>5}")
    print("=" * len(hdr))
    print(f"CORPUS -- {len(rows)} shark track(s) across {len(results)} clip(s)")
    print("=" * len(hdr))
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        s = r["_s"]
        why = "!" if s["div_sign_conflict"] else ""
        print(f"{r['video'][:33]:<34}{r['track_id']:>4}{r['n_observations']:>5}"
              f"{r['divergence_abs_median_deg'] or '-':>7}"
              f"{r['divergence_mean_signed_forward_deg'] or '-':>8}"
              f"{r['divergence_resultant_R_forward'] or '-':>7}"
              f"{r['divergence_flips_per_s'] or '-':>8}"
              f"{r['divergence_flips_per_s_white_noise'] or '-':>7}"
              f"{r['divergence_disp_over_sigma'] or '-':>7}"
              f"{s['div_verdict']:>18}{why:>5}")
    print("-" * len(hdr))
    print("  |div| = median body-vs-track angle   mean = mean signed, reversals "
          "excluded")
    print("  R_fwd = circular resultant of those (1 = one direction, 0 = "
          "scattered)")
    print(f"  flip/s = sign changes per second   wn/s = what white noise alone "
          f"would give")
    k_used = rows[0]["_s"]["div_sigma_k"] if rows else BELOW_RES_K
    print(f"  d/sig = median step / click noise; under {k_used:g}x the "
          f"direction is not resolved (--sigma-k)")
    print(f"  rotation needs R_fwd >= {ROTATION_R_MIN:.2f} AND |mean| >= "
          f"{ROTATION_MEAN_MIN:.0f} deg AND no sign disagreement in the clip")
    print(f"  tail-beat = flip/s inside {TAILBEAT_LO_HZ:.1f}-"
          f"{TAILBEAT_HI_HZ:.1f} with median |div| >= "
          f"{TAILBEAT_MIN_AMP:.0f} deg")
    print("  ! = another shark in the same clip diverges the opposite way, so "
          "camera")
    print("      rotation is ruled out for every track in that clip")

    # ---- corpus section ----
    all_gaps = [g["duration_s"] for res in results for s in res["sharks"]
                for g in s["gaps"]]
    total_obs = sum(s["n"] for r_ in results for s in r_["sharks"])
    total_frames = sum(len(r_["data"]["frames"]) for r_ in results)
    minutes = sum((s["duration"] for r_ in results for s in r_["sharks"]), 0.0) / 60.0
    refs = [(s["L_ref"], r_["stem"], s["tid"])
            for r_ in results for s in r_["sharks"] if s["L_ref"]]

    print()
    print("=" * len(hdr))
    print("CORPUS TOTALS")
    print("=" * len(hdr))
    print(f"  clips                {len(results)}")
    print(f"  shark tracks         {len(rows)}")
    print(f"  shark observations   {total_obs}")
    print(f"  annotated frames     {total_frames}")
    print(f"  shark-minutes        {minutes:.2f} min (summed on-screen track duration)")
    if all_gaps:
        print(f"  gaps (pooled)        n {len(all_gaps)}   "
              f"median {statistics.median(all_gaps):.3f}s   "
              f"p90 {pct(all_gaps, 0.9):.3f}s   max {max(all_gaps):.3f}s")
    else:
        print("  gaps (pooled)        none measured")

    print()
    if len(refs) >= 2:
        lo = min(refs)
        hi = max(refs)
        ratio = hi[0] / lo[0] if lo[0] > 0 else None
        bar = "#" * len(hdr)
        print(bar)
        print(f"  L_ref RANGE ACROSS THE CORPUS: "
              f"{lo[0]:.0f} px  ..  {hi[0]:.0f} px"
              + (f"   =  {ratio:.1f}x" if ratio else ""))
        print(f"    smallest: {lo[1]} shark {lo[2]}")
        print(f"    largest:  {hi[1]} shark {hi[2]}")
        print(f"  Apparent shark size varies {ratio:.1f}x across this footage. There is")
        print(f"  NO altitude telemetry, so this range cannot be separated into real")
        print(f"  size differences versus flight height, and pixels cannot be")
        print(f"  converted to metres. Every length here is in pixels or body lengths.")
        print(bar)
    elif refs:
        print(f"  L_ref: only one track has one ({refs[0][0]:.0f} px) -- "
              f"no range to report")
    else:
        print("  L_ref range: insufficient data")

    print()
    print(HEADING_BIAS_NOTE)
    print(f"wrote {out_path[len(ROOT) + 1:] if out_path.startswith(ROOT + os.sep) else out_path}")


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Per-track and per-video statistics from an annotate.py points CSV.")
    ap.add_argument("points_csv", nargs="*")
    ap.add_argument("--all", action="store_true",
                    help="cross-clip mode: one row per shark track over every CSV given, "
                         "written to summary/corpus_summary.csv")
    ap.add_argument("--fps", type=float, default=None,
                    help="override the frame rate (default: derived from the CSV)")
    ap.add_argument("--board-step", type=int, default=None,
                    help="board annotation interval (default: inferred)")
    ap.add_argument("--max-flexion", type=float, default=0.20,
                    help="exclude observations with a flexion index above this from the "
                         "filtered length statistics (default: 0.20)")
    ap.add_argument("--smooth", type=int, default=3,
                    help="window for the circular moving average of the heading series "
                         "(default: 3)")
    ap.add_argument("--sigma-k", type=float, default=BELOW_RES_K,
                    help=("how many multiples of the click noise the median "
                          "per-interval displacement must exceed before a "
                          "direction is considered resolved "
                          f"(default {BELOW_RES_K:g}). Below it a track is "
                          "labelled below-resolution and earns no other "
                          "verdict."))
    ap.add_argument("--quiet", action="store_true", help="write the CSV, print little")
    a = ap.parse_args()

    paths = []
    for p in a.points_csv:
        paths.extend(sorted(glob.glob(p)) if any(c in p for c in "*?[") else [p])
    if not paths:
        die("no points CSV given")
    if a.smooth < 1:
        die("--smooth must be >= 1")

    if a.all:
        run_corpus(paths, a)
        return

    if len(paths) > 1:
        die(f"{len(paths)} CSVs given; use --all for cross-clip mode")

    res = analyze(paths[0], a)
    out_path = write_summary_csv(res)
    if a.quiet:
        print(out_path)
        return
    print_report(res)
    print("=" * W)
    print(f"wrote {out_path[len(ROOT) + 1:] if out_path.startswith(ROOT + os.sep) else out_path}")


if __name__ == "__main__":
    main()
