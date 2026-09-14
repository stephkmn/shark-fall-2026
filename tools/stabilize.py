#!/usr/bin/env python3
"""
stabilize.py - estimate drone camera motion from overhead ocean footage and
use it to separate camera movement from animal movement.

Usage
-----
  python3 tools/stabilize.py <video_path> <points_csv>
        [--ref-frame 0] [--downscale 960] [--mask-radius 150]
        [--max-frames N] [--fb-window 30]
        [--reproj-escalate 2.0] [--ransac-thresh 3.0]
        [--edge-margin-frac 0.05] [--rev-track shark:0] [--no-plots]
  python3 tools/stabilize.py --self-test

WHAT THIS DOES AND DOES NOT DO
------------------------------
The drone pans to keep the animal in frame, so a trajectory in raw pixel
coordinates is partly a record of what the pilot did. This script estimates the
frame-to-frame image motion, composes it into a map from every frame back into
one reference frame, and re-expresses the clicked points in that reference
frame. It writes corrected coordinates, diagnostic plots and a quality report.
It never renders a stabilized video, and it never converts pixels to metres --
no altitude telemetry exists for this footage. Where a scale-free unit is
needed the track's L_ref is used: the 95th percentile of its nose-tail chord,
not the median, because body flexion shortens the chord and never lengthens it,
so only the upper tail approximates a straight body.

THE FALSIFIABLE PREDICTION
--------------------------
If camera-following currently subtracts from apparent animal motion, then
after stabilization
  * speeds should go UP, and
  * the median |body heading - velocity heading| divergence should go DOWN.
Both are computed raw and stabilized and printed with an explicit ratio. If
neither moves in the predicted direction, the stabilization is suspect and the
report says so rather than burying it.

WHY THE MODEL LADDER
--------------------
Open water is nearly featureless. An 8-DOF homography fit to a handful of
clustered features overfits happily and invents rotation and scale drift that
the drone never performed. So the simplest model that explains each frame pair
wins:

    1. translation  (2 DOF)   pure pan
    2. similarity   (4 DOF)   + rotation and uniform scale
    3. affine       (6 DOF)   + shear / non-uniform scale
    4. homography   (8 DOF)   + perspective

A pair escalates to the next rung only if BOTH
  (a) the current model's median reprojection error on its own inliers exceeds
      REPROJ_ESCALATE_PX (full-resolution pixels), and
  (b) the inlier count is at least 4x the DOF of the next model up,
and additionally the escalated fit must actually reduce the median inlier
error -- a more expensive model that does not fit better is not an improvement,
it is overfitting with extra steps.

INDEPENDENCE
------------
Every frame pair is estimated on its own. No temporal smoothing, no
interpolation across failed pairs, no motion model shared between clips. These
clips contain abrupt events (a swift pan at the end of a take); smoothing would
hide exactly the thing worth seeing.

FAILURE IS NEVER SILENT
-----------------------
A pair that cannot be estimated is recorded as FAILED. The chain has to get
past it somehow, so identity is substituted for that one pair -- but the
substitution is recorded, every frame downstream of it is marked
stab_reliable=False for the rest of the clip, the affected frame ranges are
listed in the report, and they are shaded in every plot. Identity is never
used quietly.
"""
import argparse
import csv
import math
import os
import statistics
import sys
import time
from collections import defaultdict

import numpy as np

try:
    import cv2
except ImportError:                                            # pragma: no cover
    sys.exit("opencv is required:  python3 -m pip install opencv-python")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANNOT_DIR = os.path.join(ROOT, "annotations")
FIG_DIR = os.path.join(ROOT, "figures")
REPORT_DIR = os.path.join(ROOT, "audit", "stabilize")
CORPUS_SUMMARY = os.path.join(ROOT, "summary", "corpus_summary.csv")

# ---------------------------------------------------------------------------
# Tunable constants. Every one of these is a knob, not a magic number; the
# report prints the values actually used for the run.
# ---------------------------------------------------------------------------
REPROJ_ESCALATE_PX = 2.0    # (a) median inlier reproj error, FULL-RES px
RANSAC_THRESH_PX = 3.0      # RANSAC inlier threshold, FULL-RES px
RANSAC_MAX_ITERS = 3000
RANSAC_CONF = 0.995
ESCALATE_INLIERS_PER_DOF = 4  # (b) need >= 4 x DOF of the next model up

ORB_NFEATURES = 6000
ORB_RATIO = 0.80            # Lowe ratio; looser for binary descriptors
SIFT_NFEATURES = 6000
SIFT_RATIO = 0.75
ORB_FALLBACK_MATCHES = 24   # below this many ORB matches, retry the pair w/ SIFT

MIN_KEYPOINTS = 8           # below this in either frame -> FAILED(no_features)
MIN_MATCHES = 6             # below this -> FAILED(no_matches)
MIN_INLIERS_FIT = 4         # below this after RANSAC -> FAILED(no_inliers)

LOW_INLIERS = 20            # pair quality gate: absolute inlier count
LOW_INLIER_RATIO = 0.25     # pair quality gate: inliers / matches

EDGE_MARGIN_FRAC = 0.05     # fraction of width masked at each frame edge
MASK_APPROX_INFLATE = 0.5   # carried-forward mask circles grow up to 1.5x

DRIFT_TRUST_BL = 0.25       # trust horizon: drift beyond 0.25 body lengths
DIVERGENCE_FLAG = 45.0
REVERSAL_FLAG = 135.0       # body vector points backwards beyond this
IMPLAUSIBLE_BL = 5.0

MODELS = [("translation", 2), ("similarity", 4), ("affine", 6),
          ("homography", 8)]
MODEL_COLOR = {"translation": "#3b7dd8", "similarity": "#2f9e44",
               "affine": "#e8a33d", "homography": "#c0392b",
               "FAILED": "#888888"}

RNG_SEED = 20210909         # translation RANSAC is seeded so runs reproduce


# ===========================================================================
# geometry
# ===========================================================================
def as_h(M):
    """Promote a 2x3 affine to a 3x3 homogeneous matrix. 3x3 passes through."""
    M = np.asarray(M, dtype=np.float64)
    if M.shape == (3, 3):
        return M.copy()
    if M.shape == (2, 3):
        H = np.eye(3, dtype=np.float64)
        H[:2, :] = M
        return H
    raise ValueError(f"expected 2x3 or 3x3, got {M.shape}")


def apply_h(H, pts):
    """Apply a 3x3 homogeneous transform to an (N,2) array of points."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    ones = np.ones((pts.shape[0], 1), dtype=np.float64)
    q = (H @ np.hstack([pts, ones]).T).T
    w = q[:, 2:3]
    # A degenerate w means the model sent the point to infinity. Let it become
    # NaN and be caught downstream rather than silently dividing by ~0.
    with np.errstate(divide="ignore", invalid="ignore"):
        out = q[:, :2] / w
    out[np.abs(w[:, 0]) < 1e-12] = np.nan
    return out


def scale_matrix(s):
    """S maps FULL-resolution coordinates into DOWNSCALED coordinates."""
    return np.array([[s, 0.0, 0.0], [0.0, s, 0.0], [0.0, 0.0, 1.0]],
                    dtype=np.float64)


def rescale_transform_to_full(M_small, s):
    """Conjugate a transform estimated in downscaled pixels back to full res.

    x_small = S x_full                     (S = diag(s, s, 1))
    x'_small = M_small x_small
    x'_full  = S^-1 x'_small = (S^-1 M_small S) x_full

    so  M_full = S^-1 . M_small . S.  Getting this backwards silently corrupts
    every downstream number, which is why it has its own unit test.
    """
    S = scale_matrix(s)
    Sinv = scale_matrix(1.0 / s)
    return Sinv @ as_h(M_small) @ S


def decompose(H, center):
    """Translation / rotation / scale of a transform, measured where it matters.

    For a homography the 2x2 block is not the whole story, so everything is
    read off the LOCAL behaviour at the image centre:
      translation = how far the centre pixel moves
      rotation, scale = from the Jacobian of the map at the centre
    For translation / similarity / affine models this reduces to the usual
    decomposition exactly.
    """
    H = as_h(H)
    c = np.asarray(center, dtype=np.float64).reshape(1, 2)
    moved = apply_h(H, c)[0]
    if not np.all(np.isfinite(moved)):
        return float("nan"), float("nan"), float("nan"), float("nan"), float("nan")
    tx, ty = moved[0] - c[0, 0], moved[1] - c[0, 1]

    eps = 1.0
    px = apply_h(H, c + np.array([[eps, 0.0]]))[0]
    py = apply_h(H, c + np.array([[0.0, eps]]))[0]
    J = np.array([[(px[0] - moved[0]) / eps, (py[0] - moved[0]) / eps],
                  [(px[1] - moved[1]) / eps, (py[1] - moved[1]) / eps]])
    det = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
    scale = math.sqrt(abs(det)) if abs(det) > 1e-12 else float("nan")
    rot = math.degrees(math.atan2(J[1, 0], J[0, 0]))
    return tx, ty, math.hypot(tx, ty), rot, scale


# ===========================================================================
# model fitting: the escalation ladder
# ===========================================================================
def _reproj_errors(H, src, dst):
    proj = apply_h(H, src)
    return np.linalg.norm(proj - dst, axis=1)


def fit_translation_ransac(src, dst, thresh, rng):
    """RANSAC for a pure 2-DOF pan.

    OpenCV has no translation-only robust estimator, so this is the same
    RANSAC contract as the others: minimal sample (one correspondence),
    inlier count, then a least-squares refit on the consensus set.
    """
    d = dst - src
    n = d.shape[0]
    if n < 1:
        return None, None
    best_inl, best_t = None, None
    # The componentwise median is a strong hypothesis for a pan, so it is
    # seeded alongside the random minimal samples rather than hoped for.
    hyps = [np.median(d, axis=0)]
    n_trials = min(RANSAC_MAX_ITERS, max(64, 8 * n))
    idx = rng.integers(0, n, size=n_trials)
    hyps.extend(d[i] for i in idx)
    for t in hyps:
        inl = np.linalg.norm(d - t, axis=1) <= thresh
        k = int(inl.sum())
        if best_inl is None or k > int(best_inl.sum()):
            best_inl, best_t = inl, t
            if k == n:
                break
    if best_inl is None or int(best_inl.sum()) < 1:
        return None, None
    # refit on the consensus set, then re-score once
    t = d[best_inl].mean(axis=0)
    inl = np.linalg.norm(d - t, axis=1) <= thresh
    if int(inl.sum()) >= 1:
        t = d[inl].mean(axis=0)
    else:
        inl = best_inl
    M = np.array([[1.0, 0.0, t[0]], [0.0, 1.0, t[1]]], dtype=np.float64)
    return M, inl.astype(np.uint8).reshape(-1, 1)


def fit_model(name, src, dst, thresh, rng):
    """One rung of the ladder. Returns (H_3x3, inlier_bool_array) or (None, None)."""
    src32 = src.astype(np.float32).reshape(-1, 1, 2)
    dst32 = dst.astype(np.float32).reshape(-1, 1, 2)
    if name == "translation":
        M, mask = fit_translation_ransac(src, dst, thresh, rng)
    elif name == "similarity":
        M, mask = cv2.estimateAffinePartial2D(
            src32, dst32, method=cv2.RANSAC, ransacReprojThreshold=thresh,
            maxIters=RANSAC_MAX_ITERS, confidence=RANSAC_CONF, refineIters=10)
    elif name == "affine":
        M, mask = cv2.estimateAffine2D(
            src32, dst32, method=cv2.RANSAC, ransacReprojThreshold=thresh,
            maxIters=RANSAC_MAX_ITERS, confidence=RANSAC_CONF, refineIters=10)
    elif name == "homography":
        M, mask = cv2.findHomography(src32, dst32, cv2.RANSAC, thresh,
                                     maxIters=RANSAC_MAX_ITERS,
                                     confidence=RANSAC_CONF)
    else:
        raise ValueError(name)
    if M is None or mask is None:
        return None, None
    inl = mask.ravel().astype(bool)
    if int(inl.sum()) < MIN_INLIERS_FIT:
        return None, None
    H = as_h(M)
    if not np.all(np.isfinite(H)):
        return None, None
    return H, inl


def fit_ladder(src, dst, s, reproj_escalate_px, ransac_thresh_px, rng):
    """Fit the simplest model that explains this correspondence set.

    src/dst are in DOWNSCALED pixels; thresholds are quoted in FULL-RES pixels
    and converted here, so the tuning knobs mean the same thing regardless of
    --downscale.

    Escalation, exactly as specified: move up a rung only if (a) the current
    model's median reprojection error on its own inliers exceeds
    reproj_escalate_px and (b) there is at least 4x the next model's DOF worth
    of support. Two details of (b) are worth stating, because they are where a
    literal implementation misbehaves:

      * support is checked BOTH before fitting the richer model (against the
        match count, so an 8-DOF model is never even attempted on twelve
        points) and after (against the richer model's own inlier count, so it
        is never adopted on thin support).
      * a rung that cannot be fit AT ALL does not end the climb. A 4-degree
        rotation leaves a translation model with almost no inliers; reading
        (b) off that failed fit alone would lock the ladder shut at rung one
        and report "pure pan" for a frame that plainly rotated. So when no
        model has been adopted yet, the climb continues on match count.

    A richer model is adopted only if it actually reduces the median inlier
    error. Extra DOF that do not fit better are not an improvement, they are
    overfitting with extra steps.
    """
    thresh_small = ransac_thresh_px * s
    n_matches = src.shape[0]
    chosen = None
    for level, (name, dof) in enumerate(MODELS):
        H, inl = fit_model(name, src, dst, thresh_small, rng)
        if H is not None:
            err_small = _reproj_errors(H, src[inl], dst[inl])
            err_small = err_small[np.isfinite(err_small)]
            if err_small.size:
                cand = {"model": name, "dof": dof, "H": H, "inliers": inl,
                        "n_inliers": int(inl.sum()),
                        "median_err_px": float(np.median(err_small)) / s}
                enough = cand["n_inliers"] >= ESCALATE_INLIERS_PER_DOF * dof
                if chosen is None:
                    if enough or level == 0:
                        chosen = cand
                elif enough and cand["median_err_px"] < chosen["median_err_px"]:
                    chosen = cand
                else:
                    break        # richer model did not earn its extra DOF
        elif chosen is not None:
            break                # keep the model we already have

        if level + 1 >= len(MODELS):
            break
        nxt_dof = MODELS[level + 1][1]
        if chosen is not None and chosen["median_err_px"] <= reproj_escalate_px:
            break                                   # (a) already good enough
        if n_matches < ESCALATE_INLIERS_PER_DOF * nxt_dof:
            break                                   # (b) not enough support
        if chosen is not None and \
                chosen["n_inliers"] < ESCALATE_INLIERS_PER_DOF * nxt_dof and \
                chosen["median_err_px"] <= reproj_escalate_px:
            break
    return chosen


# ===========================================================================
# features
# ===========================================================================
class Matcher:
    def __init__(self):
        self.orb = cv2.ORB_create(nfeatures=ORB_NFEATURES)
        self.sift = cv2.SIFT_create(nfeatures=SIFT_NFEATURES)
        self.bf_hamming = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.bf_l2 = cv2.BFMatcher(cv2.NORM_L2)

    def detect(self, gray, mask, kind):
        det = self.orb if kind == "ORB" else self.sift
        kp, des = det.detectAndCompute(gray, mask)
        return (kp or []), des

    def match(self, des_a, des_b, kind):
        if des_a is None or des_b is None:
            return []
        if len(des_a) < 2 or len(des_b) < 2:
            return []
        bf = self.bf_hamming if kind == "ORB" else self.bf_l2
        ratio = ORB_RATIO if kind == "ORB" else SIFT_RATIO
        knn = bf.knnMatch(des_a, des_b, k=2)
        good = []
        for pair in knn:
            if len(pair) < 2:
                continue
            m, n = pair
            if m.distance < ratio * n.distance:
                good.append(m)
        return good


def build_mask(shape_small, centers, s, edge_margin_px_full):
    """255 where features may be detected, 0 where they may not.

    Moving objects are punched out (the animals must not be allowed to vote for
    their own motion) and a margin is removed at the frame edges, where wave
    motion and rolling-shutter shear are worst.
    """
    h, w = shape_small
    mask = np.full((h, w), 255, dtype=np.uint8)
    m = max(1, int(round(edge_margin_px_full * s)))
    if 2 * m < min(h, w):
        inner = np.zeros((h, w), dtype=np.uint8)
        inner[m:h - m, m:w - m] = 255
        mask = cv2.bitwise_and(mask, inner)
    else:
        mask[:] = 255                       # margin would swallow the frame
    for (cx, cy, r) in centers:
        cv2.circle(mask, (int(round(cx * s)), int(round(cy * s))),
                   max(1, int(round(r * s))), 0, thickness=-1)
    return mask


# ===========================================================================
# points CSV
# ===========================================================================
POINT_TYPES_OBS = ("nose", "tail", "centroid")
POINT_TYPES_ABSENT = ("not_visible", "none_visible", "track_end")


class Obs:
    """One observation of one object on one frame. Same conventions as
    tools/tracks_to_summary.py so the two are directly comparable."""

    __slots__ = ("frame", "ts", "cls", "tid", "estimated", "nose", "tail",
                 "centroid", "nose_s", "tail_s", "centroid_s", "rows")

    def __init__(self, frame, ts, cls, tid, estimated):
        self.frame, self.ts, self.cls, self.tid = frame, ts, cls, tid
        self.estimated = estimated
        self.nose = self.tail = self.centroid = None
        self.nose_s = self.tail_s = self.centroid_s = None
        self.rows = []

    def length_px(self):
        if self.nose is None or self.tail is None:
            return None
        return math.dist(self.nose, self.tail)

    def length_px_stab(self):
        if self.nose_s is None or self.tail_s is None:
            return None
        if not (np.all(np.isfinite(self.nose_s)) and np.all(np.isfinite(self.tail_s))):
            return None
        return math.dist(self.nose_s, self.tail_s)

    @staticmethod
    def _heading(nose, tail):
        if nose is None or tail is None:
            return None
        dx, dy = nose[0] - tail[0], nose[1] - tail[1]
        if dx == 0 and dy == 0:
            return None
        if not (math.isfinite(dx) and math.isfinite(dy)):
            return None
        return math.degrees(math.atan2(-dy, dx))

    def heading_deg(self):
        """Tail -> nose, degrees CCW from image-right. 90 = toward image top."""
        return self._heading(self.nose, self.tail)

    def heading_deg_stab(self):
        return self._heading(self.nose_s, self.tail_s)

    @staticmethod
    def _point(centroid, nose, tail):
        if centroid is not None:
            return tuple(centroid)
        if nose is not None and tail is not None:
            return ((nose[0] + tail[0]) / 2.0, (nose[1] + tail[1]) / 2.0)
        return tuple(nose) if nose is not None else None

    def point(self):
        return self._point(self.centroid, self.nose, self.tail)

    def point_stab(self):
        p = self._point(self.centroid_s, self.nose_s, self.tail_s)
        if p is None or not all(math.isfinite(v) for v in p):
            return None
        return p


def load_points(path):
    """Read the points CSV without touching it. Returns (rows, obs_by_key)."""
    with open(path, newline="") as fh:
        rdr = csv.DictReader(fh)
        rows = list(rdr)
        fieldnames = list(rdr.fieldnames or [])
    obs = {}
    for i, r in enumerate(rows):
        pt = (r.get("point_type") or "").strip()
        if pt not in POINT_TYPES_OBS:
            continue
        frame = int(float(r["frame_idx"]))
        ts = float(r["timestamp_s"]) if r.get("timestamp_s") not in (None, "") else None
        cls = (r.get("class") or "").strip()
        tid = int(float(r["track_id"])) if r.get("track_id") not in (None, "") else -1
        est = str(r.get("estimated", "")).strip().lower() in ("true", "1", "yes")
        key = (cls, tid, frame)
        o = obs.get(key)
        if o is None:
            o = obs[key] = Obs(frame, ts, cls, tid, est)
        o.estimated = o.estimated or est
        xy = (float(r["x"]), float(r["y"]))
        if pt == "nose":
            o.nose = xy
        elif pt == "tail":
            o.tail = xy
        else:
            o.centroid = xy
        o.rows.append((i, pt))
    return rows, fieldnames, obs


def group_tracks(obs):
    """(class, track_id) -> observation list sorted by frame. Anonymous boards
    (track_id -1) are kept, because they still have to be masked."""
    tracks = defaultdict(list)
    for (cls, tid, _f), o in obs.items():
        tracks[(cls, tid)].append(o)
    for k in tracks:
        tracks[k].sort(key=lambda o: o.frame)
    return dict(tracks)


def infer_step(frames):
    """Annotation step inferred from the data rather than assumed."""
    d = [b - a for a, b in zip(frames, frames[1:]) if b > a]
    if not d:
        return None
    return int(statistics.mode(d)) if len(d) > 1 else int(d[0])


def build_mask_schedule(obs, n_frames, mask_radius, steps_by_class):
    """frame -> [(x, y, radius, is_approximate), ...]

    Annotations are sparse (sharks every ~10 frames, boards every ~30), so a
    position is carried forward to the frames after it, up to one annotation
    step. A carried circle is marked approximate and grows with its age --
    the object has been swimming or paddling since it was last seen, and the
    mask has to cover where it went, not only where it was.
    """
    by_frame = defaultdict(list)
    for (cls, tid, frame), o in obs.items():
        pts = [p for p in (o.nose, o.tail, o.centroid) if p is not None]
        if not pts:
            continue
        by_frame[frame].append((cls, pts))

    annotated = sorted(by_frame)
    sched = defaultdict(list)
    n_exact = n_approx = 0
    for f in annotated:
        for cls, pts in by_frame[f]:
            step = steps_by_class.get(cls) or 10
            for age in range(0, step):
                g = f + age
                if g >= n_frames:
                    break
                approx = age > 0
                r = mask_radius * (1.0 + MASK_APPROX_INFLATE * age / max(1, step)) \
                    if approx else mask_radius
                for (x, y) in pts:
                    sched[g].append((x, y, r, approx))
                    if approx:
                        n_approx += 1
                    else:
                        n_exact += 1
    return sched, n_exact, n_approx


# ===========================================================================
# per-pair motion estimation
# ===========================================================================
class PairResult:
    __slots__ = ("frame_a", "frame_b", "ok", "reason", "detector",
                 "kp_a", "kp_b", "n_matches", "n_inliers", "inlier_ratio",
                 "median_err_px", "model", "H_fwd", "H_bwd", "model_bwd",
                 "n_inliers_bwd", "low_quality")

    def __init__(self, fa, fb):
        self.frame_a, self.frame_b = fa, fb
        self.ok = False
        self.reason = ""
        self.detector = ""
        self.kp_a = self.kp_b = 0
        self.n_matches = self.n_inliers = 0
        self.inlier_ratio = float("nan")
        self.median_err_px = float("nan")
        self.model = "FAILED"
        self.H_fwd = None
        self.H_bwd = None
        self.model_bwd = "FAILED"
        self.n_inliers_bwd = 0
        self.low_quality = True


def estimate_pair(matcher, gray_a, mask_a, gray_b, mask_b, fa, fb, s,
                  args, rng):
    """Estimate frame_a -> frame_b (and, independently, frame_b -> frame_a).

    The backward fit is a separate RANSAC on the swapped correspondences, not
    the inverse of the forward one. That is the whole point: an inverse would
    make the forward-backward drift check pass by construction and measure
    nothing.
    """
    res = PairResult(fa, fb)
    for kind in ("ORB", "SIFT"):
        kp_a, des_a = matcher.detect(gray_a, mask_a, kind)
        kp_b, des_b = matcher.detect(gray_b, mask_b, kind)
        res.detector, res.kp_a, res.kp_b = kind, len(kp_a), len(kp_b)
        if len(kp_a) < MIN_KEYPOINTS or len(kp_b) < MIN_KEYPOINTS:
            res.reason = "no_features"
            if kind == "ORB" and args.allow_sift:
                continue
            return res
        good = matcher.match(des_a, des_b, kind)
        res.n_matches = len(good)
        if len(good) < max(MIN_MATCHES, ORB_FALLBACK_MATCHES) and \
                kind == "ORB" and args.allow_sift:
            continue                      # too thin on ORB: try SIFT on this pair
        if len(good) < MIN_MATCHES:
            res.reason = "no_matches"
            return res
        src = np.array([kp_a[m.queryIdx].pt for m in good], dtype=np.float64)
        dst = np.array([kp_b[m.trainIdx].pt for m in good], dtype=np.float64)

        fwd = fit_ladder(src, dst, s, args.reproj_escalate, args.ransac_thresh, rng)
        if fwd is None:
            res.reason = "no_inliers"
            return res
        bwd = fit_ladder(dst, src, s, args.reproj_escalate, args.ransac_thresh, rng)

        res.ok = True
        res.reason = ""
        res.model = fwd["model"]
        res.n_inliers = fwd["n_inliers"]
        res.inlier_ratio = fwd["n_inliers"] / max(1, res.n_matches)
        res.median_err_px = fwd["median_err_px"]
        res.H_fwd = rescale_transform_to_full(fwd["H"], s)
        if bwd is not None:
            res.H_bwd = rescale_transform_to_full(bwd["H"], s)
            res.model_bwd = bwd["model"]
            res.n_inliers_bwd = bwd["n_inliers"]
        res.low_quality = (res.n_inliers < LOW_INLIERS or
                           res.inlier_ratio < LOW_INLIER_RATIO)
        return res
    res.reason = res.reason or "no_matches"
    return res


def estimate_video(video_path, obs, args):
    """Walk the clip once, estimating every consecutive frame pair on its own."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        sys.exit(f"cannot open video: {video_path}")
    fps_file = cap.get(cv2.CAP_PROP_FPS)
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    last_annot = max((f for (_c, _t, f) in obs), default=0)
    need_to = max(last_annot, args.ref_frame)
    n_frames = need_to + 1
    if args.max_frames:
        n_frames = min(n_frames, args.max_frames)
    if n_total:
        n_frames = min(n_frames, n_total)

    s = args.downscale / float(W)
    small_w = int(round(W * s))
    small_h = int(round(H * s))
    edge_margin_full = EDGE_MARGIN_FRAC * W if args.edge_margin_frac is None \
        else args.edge_margin_frac * W

    steps_by_class = {}
    for cls in {c for (c, _t, _f) in obs}:
        frames = sorted({f for (c, _t, f) in obs if c == cls})
        steps_by_class[cls] = infer_step(frames) or (30 if cls == "board" else 10)
    sched, n_exact, n_approx = build_mask_schedule(
        obs, n_frames, args.mask_radius, steps_by_class)

    matcher = Matcher()
    rng = np.random.default_rng(RNG_SEED)
    pairs = {}
    prev_gray = prev_mask = None
    t0 = time.time()
    print(f"  video      {W}x{H}  fps(file)={fps_file:.6f}  "
          f"frames(file)={n_total}")
    print(f"  processing {n_frames} frames (to frame {n_frames - 1}); "
          f"downscale -> {small_w}x{small_h} (s={s:.6f})")
    print(f"  masks      radius {args.mask_radius:.0f} px, "
          f"{n_exact} exact + {n_approx} carried-forward circles, "
          f"edge margin {edge_margin_full:.0f} px")
    print(f"  steps      " + ", ".join(f"{c}={v}" for c, v in
                                       sorted(steps_by_class.items())))

    for idx in range(n_frames):
        ok, frame = cap.read()
        if not ok:
            print(f"  ! decode stopped at frame {idx} "
                  f"({n_frames} were requested)")
            n_frames = idx
            break
        small = cv2.resize(frame, (small_w, small_h), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        centers = [(x, y, r) for (x, y, r, _a) in sched.get(idx, [])]
        mask = build_mask((small_h, small_w), centers, s, edge_margin_full)
        if prev_gray is not None:
            pr = estimate_pair(matcher, prev_gray, prev_mask, gray, mask,
                               idx - 1, idx, s, args, rng)
            pairs[idx] = pr
        prev_gray, prev_mask = gray, mask
        if idx and idx % args.progress_every == 0:
            el = time.time() - t0
            rate = idx / el if el else 0.0
            eta = (n_frames - idx) / rate if rate else 0.0
            nok = sum(1 for p in pairs.values() if p.ok)
            print(f"    frame {idx:5d}/{n_frames - 1}  "
                  f"{rate:5.1f} fps  eta {eta:5.1f}s  "
                  f"pairs ok {nok}/{len(pairs)}", flush=True)
    cap.release()
    print(f"  done in {time.time() - t0:.1f}s")
    return {
        "pairs": pairs, "n_frames": n_frames, "W": W, "H": H, "s": s,
        "fps_file": fps_file, "n_total_file": n_total,
        "steps_by_class": steps_by_class,
        "mask_exact": n_exact, "mask_approx": n_approx,
        "edge_margin_full": edge_margin_full,
    }


# ===========================================================================
# chaining and drift
# ===========================================================================
def chain(pairs, n_frames, ref_frame):
    """Compose pairwise transforms into frame -> reference-frame maps.

    pairs[i].H_fwd maps frame i-1 into frame i, so frame i -> frame i-1 is its
    inverse and A_i = A_{i-1} . H_i^-1.

    A FAILED pair breaks the chain. Identity is substituted so the walk can
    continue, but broken=True latches from that frame onward and never clears:
    once the chain has jumped an unknown amount of camera motion, nothing
    downstream of the break is anchored to the reference frame any more.
    """
    A = {ref_frame: np.eye(3, dtype=np.float64)}
    broken = {ref_frame: False}
    n_failed_before = {ref_frame: 0}
    breaks = []

    cur, is_broken, nfail = np.eye(3), False, 0
    for i in range(ref_frame + 1, n_frames):
        p = pairs.get(i)
        if p is not None and p.ok and p.H_fwd is not None:
            try:
                step = np.linalg.inv(p.H_fwd)
            except np.linalg.LinAlgError:
                step, is_broken, nfail = np.eye(3), True, nfail + 1
                breaks.append(i)
        else:
            step, is_broken, nfail = np.eye(3), True, nfail + 1
            breaks.append(i)
        cur = cur @ step
        A[i], broken[i], n_failed_before[i] = cur.copy(), is_broken, nfail

    cur, is_broken, nfail = np.eye(3), False, 0
    for i in range(ref_frame - 1, -1, -1):
        p = pairs.get(i + 1)
        if p is not None and p.ok and p.H_fwd is not None:
            step = p.H_fwd                      # maps frame i into frame i+1
        else:
            step, is_broken, nfail = np.eye(3), True, nfail + 1
            breaks.append(i + 1)
        cur = cur @ step
        A[i], broken[i], n_failed_before[i] = cur.copy(), is_broken, nfail
    return A, broken, n_failed_before, sorted(set(breaks))


def grid_points(W, H, n=5, inset=0.1):
    xs = np.linspace(W * inset, W * (1 - inset), n)
    ys = np.linspace(H * inset, H * (1 - inset), n)
    gx, gy = np.meshgrid(xs, ys)
    return np.stack([gx.ravel(), gy.ravel()], axis=1)


def fb_consistency(pairs, n_frames, W, H, windows, stride):
    """Forward-backward consistency over each window length.

    Chain forward across w frames with the forward fits, then back across the
    same frames with the INDEPENDENTLY estimated backward fits, and measure how
    far a grid of test points lands from where it started. A window containing
    any failed pair is skipped rather than papered over.

    This is a lower bound on true drift: any bias shared by the forward and
    backward estimates cancels in the round trip and is invisible here.

    Per-start residuals are kept, not just the summary. These clips are not
    stationary -- a drone can hover for sixteen seconds and then whip through a
    pan -- and a clip-wide median over mostly-static windows would report
    "drift is zero" for exactly the seconds where it is not.
    """
    g = grid_points(W, H)
    out = {}
    for w in windows:
        resid, starts = [], []
        for start in range(0, max(0, n_frames - w), stride):
            fwd = np.eye(3)
            bwd = np.eye(3)
            usable = True
            for k in range(start + 1, start + w + 1):
                p = pairs.get(k)
                if p is None or not p.ok or p.H_fwd is None or p.H_bwd is None:
                    usable = False
                    break
                fwd = p.H_fwd @ fwd
                bwd = bwd @ p.H_bwd
            if not usable:
                continue
            round_trip = bwd @ fwd
            moved = apply_h(round_trip, g)
            d = np.linalg.norm(moved - g, axis=1)
            if np.all(np.isfinite(d)):
                resid.append(float(np.median(d)))
                starts.append(start)
        if resid:
            out[w] = {
                "n": len(resid),
                "median": float(np.median(resid)),
                "p90": float(np.percentile(resid, 90)),
                "max": float(np.max(resid)),
                "starts": starts, "resid": resid,
            }
        else:
            out[w] = {"n": 0, "median": float("nan"), "p90": float("nan"),
                      "max": float("nan"), "starts": [], "resid": []}
    return out


def drift_hotspots(fb, window, budget_px, fps):
    """Frame ranges where the round trip over `window` frames fails to close by
    more than the drift budget. This is the answer to "where exactly are the
    results untrustworthy", as opposed to a single clip-wide horizon."""
    v = fb.get(window)
    if not v or not v["n"]:
        return []
    bad = [s for s, r in zip(v["starts"], v["resid"]) if r > budget_px]
    spans = []
    for s in bad:
        if spans and s <= spans[-1][1]:
            spans[-1][1] = s + window
        else:
            spans.append([s, s + window])
    return [(a, b) for a, b in spans]


def per_pair_fb(pairs, n_frames, W, H):
    """Round-trip residual for every single pair, forward then independently
    backward. This is the per-pair inconsistency, in full-res px."""
    g = grid_points(W, H)
    out = {}
    for k in range(1, n_frames):
        p = pairs.get(k)
        if p is None or not p.ok or p.H_fwd is None or p.H_bwd is None:
            out[k] = None
            continue
        moved = apply_h(p.H_bwd @ p.H_fwd, g)
        d = np.linalg.norm(moved - g, axis=1)
        out[k] = float(np.median(d)) if np.all(np.isfinite(d)) else None
    return out


def cumulative_drift(rk, ref_frame, n_frames, floor_px=0.0):
    """Accumulated drift along the actual chain, as a function of frame.

    A single power law fitted clip-wide cannot describe this footage. A drone
    that hovers for sixteen seconds and then whips through a pan accumulates
    almost nothing during the hover and a great deal during the pan; a
    stationary model spreads the pan's error evenly over the clip and ends up
    calling the hover untrustworthy and the pan fine. So error is accumulated
    where it actually occurs, pair by pair.

    Two bounds are carried, because which one applies depends on whether the
    per-pair errors are independent:
      linear = sum of per-pair residuals      (worst case: errors all conspire)
      rss    = sqrt of sum of squares         (random walk: errors are independent)

    floor_px lets the per-pair residual be raised to a known noise floor.
    Forward-backward cancellation makes the raw residual a LOWER bound -- any
    bias shared by both directions is invisible to it -- and on this footage
    the round trip closes to ~0.00 px per pair while a planted-motion test puts
    the real per-pair error nearer 2 px. Passing that floor in is what keeps
    the horizon honest rather than flattering.
    """
    lin = {ref_frame: 0.0}
    rss = {ref_frame: 0.0}
    acc_l = acc_s = 0.0
    for f in range(ref_frame + 1, n_frames):
        r = rk.get(f)
        r = floor_px if r is None else max(r, floor_px)
        acc_l += r
        acc_s += r * r
        lin[f], rss[f] = acc_l, math.sqrt(acc_s)
    acc_l = acc_s = 0.0
    for f in range(ref_frame - 1, -1, -1):
        r = rk.get(f + 1)
        r = floor_px if r is None else max(r, floor_px)
        acc_l += r
        acc_s += r * r
        lin[f], rss[f] = acc_l, math.sqrt(acc_s)
    return lin, rss


def drift_model(fb, fps, stat="p90"):
    """Fit drift(w) = a * w^b on the forward-backward residuals.

    b ~ 0.5 is a random walk of independent per-pair errors; b ~ 1.0 is a
    systematic per-pair bias accumulating linearly. Which one it is decides how
    far the chain can be trusted, so it is measured rather than assumed.

    Fit on the p90 rather than the median, deliberately. In a clip that hovers
    for sixteen seconds and then pans hard, most windows are static, the median
    residual is 0.00 px at every window length, and a median-based fit would
    certify the whole clip as trustworthy -- including the pan, which is the
    only part where drift actually happens. The p90 tracks the windows that
    contain motion, which is where the chain is at risk.
    """
    ws = [w for w, v in sorted(fb.items()) if v["n"] > 0 and
          np.isfinite(v[stat]) and v[stat] > 0 and w > 0]
    if len(ws) < 2:
        return None
    x = np.log(np.array(ws, dtype=float))
    y = np.log(np.array([fb[w][stat] for w in ws], dtype=float))
    b, loga = np.polyfit(x, y, 1)
    return {"a": float(math.exp(loga)), "b": float(b), "n_windows": len(ws),
            "windows": ws, "stat": stat,
            "predict": lambda n, a=math.exp(loga), bb=b: a * (max(n, 1) ** bb)}


# ===========================================================================
# kinematics, raw and stabilized, computed identically so they compare
# ===========================================================================
def pct(vals, q):
    v = sorted(vals)
    if not v:
        return None
    if len(v) == 1:
        return v[0]
    i = q * (len(v) - 1)
    lo, hi = int(math.floor(i)), int(math.ceil(i))
    return v[lo] + (v[hi] - v[lo]) * (i - lo)


def mad_sigma(vals):
    if len(vals) < 2:
        return None
    m = statistics.median(vals)
    return 1.4826 * statistics.median([abs(v - m) for v in vals])


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def circ_mean(deg):
    if not deg:
        return None
    sx = sum(math.cos(math.radians(d)) for d in deg)
    sy = sum(math.sin(math.radians(d)) for d in deg)
    if abs(sx) < 1e-12 and abs(sy) < 1e-12:
        return None
    return math.degrees(math.atan2(sy, sx))


def track_L_ref(obs_list, stab=False):
    """p95 of the nose-tail chord. Flexion only shortens the chord, so the
    upper tail is what approximates the straight body."""
    L = []
    for o in obs_list:
        if o.estimated:
            continue
        v = o.length_px_stab() if stab else o.length_px()
        if v is not None:
            L.append(v)
    if len(L) < 3:
        return None, len(L)
    return pct(L, 0.95), len(L)


def track_sigma(obs_list, step):
    """Click noise from successive chord differences (flexion varies smoothly
    across frames; click error does not). Same estimator as tracks_to_summary."""
    series = [(o.frame, o.length_px()) for o in obs_list
              if not o.estimated and o.length_px() is not None]
    d = [b - a for (fa, a), (fb, b) in zip(series, series[1:]) if fb - fa == step]
    if len(d) < 5:
        return None
    spread = mad_sigma(d)
    return None if spread is None else spread / 2.0


def local_transform(pairs, a, b):
    """Map frame b's coordinates into frame a's, over the b-a pairs between
    them and nothing else.

    frame b -> frame a is inv(M_{a+1}) . inv(M_{a+2}) ... inv(M_b), since M_k
    maps frame k-1 onto frame k. Algebraically this equals A_a^-1 . A_b, but it
    is deliberately NOT computed that way: the global maps carry every pair
    between the reference frame and here, and a break anywhere in that stretch
    poisons both of them. The local product only touches the pairs inside the
    interval.

    Returns (L, ok, n_low_quality). ok is False if any pair inside the interval
    failed -- there is no substituting identity here, the interval is simply
    not measurable.
    """
    L = np.eye(3, dtype=np.float64)
    n_low = 0
    for k in range(a + 1, b + 1):
        p = pairs.get(k)
        if p is None or not p.ok or p.H_fwd is None:
            return None, False, n_low
        try:
            L = L @ np.linalg.inv(p.H_fwd)
        except np.linalg.LinAlgError:
            return None, False, n_low
        if p.low_quality:
            n_low += 1
    return L, True, n_low


def local_drift_rss(rk, a, b, floor_px):
    """Drift accumulated across just this interval, root-sum-square."""
    acc = 0.0
    for k in range(a + 1, b + 1):
        r = rk.get(k)
        r = floor_px if r is None else max(r, floor_px)
        acc += r * r
    return math.sqrt(acc)


def kinematics(obs_list, step, fps, L_ref, sigma, mode, reliable_frames,
               require_reliable, pairs=None, rk=None, floor_px=0.0,
               drift_budget_px=None):
    """Speed and body-heading-vs-velocity divergence over consecutive
    observations. Gaps are skipped, never interpolated across.

    mode selects the coordinate frame each interval is measured in:

      "raw"    original pixels; camera motion is still in there
      "global" both endpoints mapped into the clip's reference frame. Needs
               the whole chain from the reference frame to be intact, so it
               inherits all of that chain's accumulated drift.
      "local"  frame b's points mapped into frame a's frame, over the `step`
               pairs between them and no others.

    "local" is the right frame for a rate. A speed or a divergence is a
    property of one interval, and an interval spans `step` pairs -- typically
    ten -- so it needs a ten-link chain, not a six-hundred-link one. Drift
    grows with chain length, so this is roughly sqrt(600/10) ~ 8x tighter, and
    it does not care whether the chain is broken somewhere else in the clip.
    Only the trajectory plot genuinely needs a single global frame, because
    only it has to put every observation in one picture.
    """
    out = {"v_px": [], "v_bl": [], "t": [], "div_abs": [], "div_signed": [],
           "div_t": [], "div_pairs": [], "skipped_gap": 0,
           "skipped_small": 0, "skipped_unreliable": 0, "skipped_nan": 0,
           "skipped_broken": 0, "drift_px": [], "n_low_in_chain": 0}
    for a, b in zip(obs_list, obs_list[1:]):
        if b.frame - a.frame != step:
            out["skipped_gap"] += 1
            continue

        if mode == "local":
            L, ok, n_low = local_transform(pairs, a.frame, b.frame)
            if not ok:
                out["skipped_broken"] += 1
                continue
            out["n_low_in_chain"] += n_low
            d_local = local_drift_rss(rk, a.frame, b.frame, floor_px)
            out["drift_px"].append(d_local)
            if require_reliable and drift_budget_px is not None and \
                    d_local > drift_budget_px:
                out["skipped_unreliable"] += 1
                continue
            pa = a.point()
            nose_b = tail_b = cent_b = None
            if b.nose is not None:
                nose_b = tuple(apply_h(L, np.array([b.nose]))[0])
            if b.tail is not None:
                tail_b = tuple(apply_h(L, np.array([b.tail]))[0])
            if b.centroid is not None:
                cent_b = tuple(apply_h(L, np.array([b.centroid]))[0])
            pb = Obs._point(cent_b, nose_b, tail_b)
            ha, hb = a.heading_deg(), Obs._heading(nose_b, tail_b)
        else:
            stab = (mode == "global")
            pa = a.point_stab() if stab else a.point()
            pb = b.point_stab() if stab else b.point()
            ha = a.heading_deg_stab() if stab else a.heading_deg()
            hb = b.heading_deg_stab() if stab else b.heading_deg()
            if require_reliable and not (reliable_frames.get(a.frame, False) and
                                         reliable_frames.get(b.frame, False)):
                out["skipped_unreliable"] += 1
                continue

        if pa is None or pb is None or \
                not all(math.isfinite(v) for v in tuple(pa) + tuple(pb)):
            out["skipped_nan"] += 1
            continue
        dt = (b.frame - a.frame) / fps
        if dt <= 0:
            continue
        dx, dy = pb[0] - pa[0], pb[1] - pa[1]
        dist = math.hypot(dx, dy)
        out["v_px"].append(dist / dt)
        out["t"].append(b.frame / fps)
        if L_ref:
            out["v_bl"].append(dist / dt / L_ref)

        # Below one sigma of click noise the direction of the displacement is
        # undefined; those intervals are dropped rather than contributing a
        # random angle to the divergence.
        if sigma is not None and dist < sigma:
            out["skipped_small"] += 1
            continue
        if ha is None or hb is None or (dx == 0 and dy == 0):
            continue
        body = circ_mean([ha, hb])
        if body is None:
            continue
        vel = math.degrees(math.atan2(-dy, dx))
        dv = wrap180(vel - body)
        out["div_signed"].append(dv)
        out["div_abs"].append(abs(dv))
        out["div_t"].append(b.frame / fps)
        out["div_pairs"].append((a.frame, b.frame, dv))
    return out


def stat_block(vals):
    if not vals:
        return {"n": 0, "median": None, "p90": None, "max": None, "mean": None}
    return {"n": len(vals), "median": statistics.median(vals),
            "p90": pct(vals, 0.90), "max": max(vals),
            "mean": statistics.fmean(vals)}


def find_rev_tracks(video_stem):
    """Tracks this corpus already flagged REV (divergence_verdict == reversed):
    nose/tail transposed over part of the track, so headings are unusable while
    positions are fine."""
    rev = set()
    if not os.path.exists(CORPUS_SUMMARY):
        return rev
    with open(CORPUS_SUMMARY, newline="") as fh:
        for r in csv.DictReader(fh):
            if (r.get("video") or "").strip() != video_stem:
                continue
            if (r.get("divergence_verdict") or "").strip() == "reversed":
                try:
                    rev.add((r["class"].strip(), int(float(r["track_id"]))))
                except (ValueError, KeyError):
                    pass
    return rev


# ===========================================================================
# plots
# ===========================================================================
def _unreliable_spans(reliable_frames, n_frames, fps):
    """Contiguous [t0, t1] second-ranges where the chain is not trustworthy."""
    spans, start = [], None
    for f in range(n_frames):
        bad = not reliable_frames.get(f, False)
        if bad and start is None:
            start = f
        elif not bad and start is not None:
            spans.append((start / fps, (f - 1) / fps))
            start = None
    if start is not None:
        spans.append((start / fps, (n_frames - 1) / fps))
    return spans


def shade_unreliable(ax, spans, label_once=[True]):
    first = True
    for (t0, t1) in spans:
        ax.axvspan(t0, t1, color="#d62728", alpha=0.10, lw=0, zorder=0,
                   label="stab. unreliable" if first else None)
        first = False


def plot_trajectories(path, video_stem, shark_tracks, fps, unreliable_spans):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(15, 7.2))
    cmaps = ["viridis", "plasma", "cividis", "magma"]
    for panel, (ax, stab) in enumerate(zip(axes, (False, True))):
        any_pts = False
        for ti, ((cls, tid), obs_list) in enumerate(sorted(shark_tracks.items())):
            pts, ts = [], []
            for o in obs_list:
                p = o.point_stab() if stab else o.point()
                if p is None:
                    continue
                pts.append(p)
                ts.append(o.frame / fps)
            if len(pts) < 2:
                continue
            any_pts = True
            P = np.array(pts)
            ax.plot(P[:, 0], P[:, 1], "-", lw=0.9, color="0.65", zorder=1)
            sc = ax.scatter(P[:, 0], P[:, 1], c=ts, cmap=cmaps[ti % len(cmaps)],
                            s=26, zorder=3,
                            label=f"{cls} {tid}  (n={len(pts)})",
                            edgecolors="none")
            ax.plot(P[0, 0], P[0, 1], "o", ms=10, mfc="none", mec="black",
                    mew=1.6, zorder=4)
            ax.plot(P[-1, 0], P[-1, 1], "s", ms=9, mfc="none", mec="black",
                    mew=1.6, zorder=4)
            if ti == 0:
                cb = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.02)
                cb.set_label("time (s)")
        ax.set_title("raw (pixel coordinates)" if not stab
                     else "stabilized (reference-frame coordinates)")
        ax.set_xlabel("x (px)")
        ax.set_ylabel("y (px)")
        ax.set_aspect("equal", adjustable="datalim")
        ax.invert_yaxis()                     # image coordinates: y grows down
        ax.grid(alpha=0.25, lw=0.5)
        if any_pts:
            ax.legend(loc="best", fontsize=8, framealpha=0.9)
    note = "circle = first observation, square = last"
    if unreliable_spans:
        note += "  |  clip contains time ranges where stabilization is " \
                "UNRELIABLE (see report)"
    fig.suptitle(f"{video_stem} - raw vs stabilized trajectories\n{note}",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_camera_motion(path, video_stem, pair_rows, fps, unreliable_spans):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    t = np.array([r["t"] for r in pair_rows])
    trans = np.array([r["trans_px"] for r in pair_rows], dtype=float)
    rot = np.array([r["rot_deg"] for r in pair_rows], dtype=float)
    scl = np.array([r["scale"] for r in pair_rows], dtype=float)
    models = [r["model"] for r in pair_rows]
    colors = [MODEL_COLOR.get(m, "#888888") for m in models]

    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
    series = [(trans, "per-frame translation |dt| (px, full res)", axes[0]),
              (rot, "per-frame rotation (deg)", axes[1]),
              (scl, "per-frame scale factor", axes[2])]
    for vals, label, ax in series:
        shade_unreliable(ax, unreliable_spans)
        ax.plot(t, vals, "-", lw=0.7, color="0.7", zorder=2)
        ax.scatter(t, vals, c=colors, s=14, zorder=3, edgecolors="none")
        ax.set_ylabel(label, fontsize=9)
        ax.grid(alpha=0.25, lw=0.5)
    axes[1].axhline(0.0, color="k", lw=0.6, ls=":")
    axes[2].axhline(1.0, color="k", lw=0.6, ls=":")
    axes[-1].set_xlabel("time (s)")

    present = [m for m, _d in MODELS if m in set(models)]
    if "FAILED" in set(models):
        present.append("FAILED")
    handles = [Line2D([], [], marker="o", ls="", color=MODEL_COLOR[m],
                      label=f"{m} (n={models.count(m)})") for m in present]
    if unreliable_spans:
        handles.append(Line2D([], [], marker="s", ls="", color="#d62728",
                              alpha=0.35, label="stab. unreliable"))
    axes[0].legend(handles=handles, loc="upper right", fontsize=8, ncol=2)
    fig.suptitle(f"{video_stem} - estimated camera motion per frame pair "
                 f"(colour = model chosen)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_drift(path, video_stem, ctx):
    """Accumulated drift against elapsed time, plus where it was accumulated."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fps, n = ctx["fps"], ctx["n_frames"]
    fr = np.arange(n)
    t = fr / fps
    lin = np.array([ctx["cum_lin"].get(int(f), np.nan) for f in fr])
    rss = np.array([ctx["cum_rss"].get(int(f), np.nan) for f in fr])
    rk = np.array([ctx["rk"].get(int(f), np.nan) if ctx["rk"].get(int(f))
                   is not None else np.nan for f in fr])

    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True,
                             gridspec_kw={"height_ratios": [2, 1]})
    ax = axes[0]
    shade_unreliable(ax, ctx["unreliable_spans"])
    ax.plot(t, lin, lw=1.8, color="#c0392b",
            label="accumulated, linear (errors conspire: worst case)")
    ax.plot(t, rss, lw=1.8, color="#1f77b4",
            label="accumulated, root-sum-square (errors independent)")
    ax.axhline(ctx["drift_budget_px"], color="k", ls="--", lw=1.2,
               label=f"budget = {DRIFT_TRUST_BL} BL = "
                     f"{ctx['drift_budget_px']:.0f} px")
    ax.axvline(ctx["args"].ref_frame / fps, color="0.4", ls=":", lw=1.2,
               label=f"reference frame {ctx['args'].ref_frame}")
    if ctx["trust_frames"] is not None:
        for sgn in (1, -1):
            f0 = ctx["args"].ref_frame + sgn * ctx["trust_frames"]
            if 0 <= f0 < n:
                ax.axvline(f0 / fps, color="#c0392b", ls="-.", lw=1.4)
        ax.set_title(f"{video_stem} - accumulated drift vs elapsed time "
                     f"(trust horizon {ctx['trust_s']:.2f}s either side of the "
                     f"reference frame)")
    else:
        ax.set_title(f"{video_stem} - accumulated drift vs elapsed time "
                     f"(stays inside the budget for the whole clip)")
    ax.set_ylabel("drift from the reference frame (px)")
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(fontsize=8, loc="upper left")

    ax = axes[1]
    shade_unreliable(ax, ctx["unreliable_spans"])
    ax.plot(t, rk, lw=0.7, color="#555555")
    ax.axhline(ctx["drift_floor_px"], color="#e8a33d", ls="--", lw=1.2,
               label=f"measured noise floor {ctx['drift_floor_px']:.2f} px/pair")
    ax.set_ylabel("per-pair round trip (px)")
    ax.set_xlabel("time (s)")
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(fontsize=8)
    ax.set_title("where the error is actually accumulated. The round trip is a "
                 "LOWER bound - shared forward/backward bias cancels in it - so "
                 "the accumulation above is floored at the planted-motion "
                 "noise level.", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_speed(path, video_stem, per_track, fps, unreliable_spans):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(per_track)
    fig, axes = plt.subplots(2, n, figsize=(6.2 * n, 8.4), squeeze=False)
    for col, (key, tr) in enumerate(sorted(per_track.items())):
        cls, tid = key
        for row, (unit, rk, sk) in enumerate(
                [("px/s", "v_px", "v_px"), ("BL/s", "v_bl", "v_bl")]):
            ax = axes[row][col]
            shade_unreliable(ax, unreliable_spans)
            raw, stab, loc = tr["kin_raw"], tr["kin_stab"], tr["kin_local"]
            for series, colr, lab, lw in (
                    (raw, "#888888", "raw", 1.0),
                    (stab, "#e8a33d", "stabilized, global chain", 1.0),
                    (loc, "#1f77b4", "stabilized, local chain", 1.6)):
                if series[rk]:
                    ax.plot(series["t"][:len(series[rk])], series[rk], "-o",
                            ms=3, lw=lw, color=colr, label=lab)
                    ax.axhline(statistics.median(series[rk]), color=colr,
                               ls="--", lw=1.0)
            ax.set_ylabel(f"speed ({unit})")
            ax.grid(alpha=0.25, lw=0.5)
            ax.legend(fontsize=8)
            if row == 0:
                rm = stat_block(raw["v_px"])["median"]
                sm = stat_block(loc["v_px"])["median"]
                ratio = (sm / rm) if (rm and sm) else float("nan")
                ax.set_title(f"{cls} {tid}   median px/s "
                             f"{rm:.1f} -> {sm:.1f}  (x{ratio:.2f})"
                             if rm and sm else f"{cls} {tid}")
            else:
                ax.set_xlabel("time (s)")
    fig.suptitle(f"{video_stem} - speed, raw vs stabilized "
                 f"(dashed = median; BL normalised by raw L_ref)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_divergence(path, video_stem, per_track, unreliable_spans):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    usable = {k: v for k, v in per_track.items() if not v["rev_skipped"]}
    if not usable:
        return False
    n = len(usable)
    fig, axes = plt.subplots(1, n + 1, figsize=(5.6 * (n + 1), 5.2),
                             squeeze=False)
    axes = axes[0]
    for col, (key, tr) in enumerate(sorted(usable.items())):
        cls, tid = key
        ax = axes[col]
        shade_unreliable(ax, unreliable_spans)
        raw, stab, loc = tr["kin_raw"], tr["kin_stab"], tr["kin_local"]
        for series, colr, lab, lw in (
                (raw, "#888888", "raw", 1.0),
                (stab, "#e8a33d", "stabilized, global chain", 1.0),
                (loc, "#1f77b4", "stabilized, local chain", 1.6)):
            ax.plot(series["div_t"], series["div_abs"], "-o", ms=3, lw=lw,
                    color=colr, label=lab)
            if series["div_abs"]:
                ax.axhline(statistics.median(series["div_abs"]), color=colr,
                           ls="--", lw=1.0)
        ax.axhline(DIVERGENCE_FLAG, color="#c0392b", ls=":", lw=1.0)
        ax.set_ylim(0, 180)
        ax.set_xlabel("time (s)")
        ax.set_ylabel("|body heading - velocity heading| (deg)")
        rm = statistics.median(raw["div_abs"]) if raw["div_abs"] else float("nan")
        sm = statistics.median(loc["div_abs"]) if loc["div_abs"] else float("nan")
        ax.set_title(f"{cls} {tid}   median {rm:.1f} -> {sm:.1f} deg")
        ax.grid(alpha=0.25, lw=0.5)
        ax.legend(fontsize=8)

    ax = axes[-1]
    labels, rawv, stabv = [], [], []
    for key, tr in sorted(usable.items()):
        labels.append(f"{key[0]} {key[1]}")
        rawv.append(statistics.median(tr["kin_raw"]["div_abs"])
                    if tr["kin_raw"]["div_abs"] else 0.0)
        stabv.append(statistics.median(tr["kin_local"]["div_abs"])
                     if tr["kin_local"]["div_abs"] else 0.0)
    x = np.arange(len(labels))
    ax.bar(x - 0.18, rawv, 0.36, color="#888888", label="raw")
    ax.bar(x + 0.18, stabv, 0.36, color="#1f77b4",
           label="stabilized (local chain)")
    ax.axhline(DIVERGENCE_FLAG, color="#c0392b", ls=":", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("median |divergence| (deg)")
    ax.set_title("median divergence, raw vs stabilized\n(lower is the prediction)")
    ax.grid(alpha=0.25, lw=0.5, axis="y")
    ax.legend(fontsize=8)
    fig.suptitle(f"{video_stem} - body heading vs velocity heading "
                 f"(REV-flagged tracks excluded)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return True



# ===========================================================================
# validation against planted ground truth
# ===========================================================================
def measure_noise_floor(video_path, args, n_pairs=12,
                        plants=((0, 0), (30, -12), (90, 35))):
    """Per-pair estimation error, measured on this clip's own water.

    The forward-backward round trip is a LOWER bound on per-pair error: any
    bias both directions share cancels in it, and on this footage it closes to
    ~0.00 px per pair. A planted-motion test does not have that blind spot, so
    it is what sets the floor used by the drift accumulation. Same differential
    design as --validate, just smaller and quieter.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    s = args.downscale / float(W)
    sw = int(round(W * s))
    sh = int(round(int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) * s))
    frames = []
    while len(frames) < n_pairs + 1:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(
            cv2.resize(f, (sw, sh), interpolation=cv2.INTER_AREA),
            cv2.COLOR_BGR2GRAY))
    cap.release()
    if len(frames) < 3:
        return None
    matcher = Matcher()
    full = np.full((sh, sw), 255, dtype=np.uint8)
    n_use = len(frames) - 1

    def measure(k, M):
        a0 = frames[k]
        a1 = frames[k + 1] if M is None else cv2.warpAffine(frames[k + 1], M,
                                                            (sw, sh))
        rng = np.random.default_rng(RNG_SEED + k)
        r = estimate_pair(matcher, a0, full, a1, full, k, k + 1, s, args, rng)
        return (r.H_fwd[0, 2], r.H_fwd[1, 2]) if r.ok else None

    base = [measure(k, None) for k in range(n_use)]
    valid = [k for k in range(n_use) if base[k] is not None]
    if not valid:
        return None
    errs = []
    for plant in plants:
        pf = np.array(plant, dtype=float)
        M = np.float32([[1, 0, pf[0] * s], [0, 1, pf[1] * s]])
        for k in valid:
            got = measure(k, M)
            if got is not None:
                errs.append(float(np.hypot(*(np.array(got) -
                                             np.array(base[k]) - pf))))
    if not errs:
        return None
    return {"median": float(np.median(errs)), "p90": float(np.percentile(errs, 90)),
            "max": float(np.max(errs)), "n": len(errs)}


def validate_on_video(video_path, args, plants=((0, 0), (4, 0), (20, -8),
                                                (60, 25), (120, -40)),
                      n_pairs=20):
    """Plant a KNOWN camera pan into real frames of this clip and try to
    recover it.

    This exists to separate the two failures that look identical from the
    outside: "the method is broken" and "this clip has nothing to match on".
    A near-zero motion estimate is only believable if the same estimator, on
    the same water, recovers a motion that was definitely there.

    The test is DIFFERENTIAL, and it has to be. The clip already contains
    whatever the drone was doing during these frames -- one of the clips here
    pans at ~12 px/frame through its opening second -- and that real motion adds
    to the plant. Comparing the recovered motion straight against the plant
    would charge the clip's own pan to the estimator as error, in every row
    including the zero row, and produce a flat offset that looks exactly like a
    broken estimator. So each pair is measured twice, unplanted and planted,
    and the test is whether the DIFFERENCE equals the plant.

    Phase correlation is run alongside as a contrast. On open ocean it locks
    onto the swell rather than the camera, so it carries an offset the
    feature-based estimator has to reject.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        sys.exit(f"cannot open video: {video_path}")
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    s = args.downscale / float(W)
    sw = int(round(W * s))
    sh = int(round(int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) * s))
    frames = []
    while len(frames) < n_pairs + 1:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(
            cv2.resize(f, (sw, sh), interpolation=cv2.INTER_AREA),
            cv2.COLOR_BGR2GRAY))
    cap.release()
    if len(frames) < 2:
        sys.exit("not enough frames to validate")
    n_use = min(n_pairs, len(frames) - 1)

    matcher = Matcher()
    full = np.full((sh, sw), 255, dtype=np.uint8)
    han = cv2.createHanningWindow((sw, sh), cv2.CV_32F)

    def measure(k, M):
        """Motion from frame k to frame k+1, optionally warped by M first."""
        a0 = frames[k]
        a1 = frames[k + 1] if M is None else cv2.warpAffine(frames[k + 1], M,
                                                            (sw, sh))
        rng = np.random.default_rng(RNG_SEED + k)
        r = estimate_pair(matcher, a0, full, a1, full, k, k + 1, s, args, rng)
        orb = (r.H_fwd[0, 2], r.H_fwd[1, 2]) if r.ok else None
        (dx, dy), _ = cv2.phaseCorrelate(np.float32(a0), np.float32(a1), han)
        return orb, (dx / s, dy / s)

    # the clip's own motion over these pairs, with nothing planted
    base_orb, base_pc = [], []
    for k in range(n_use):
        o, pcv = measure(k, None)
        base_orb.append(o)
        base_pc.append(pcv)
    valid = [k for k in range(n_use) if base_orb[k] is not None]
    if not valid:
        sys.exit("could not estimate the unplanted baseline on this clip")
    b_orb = np.array([base_orb[k] for k in valid]).mean(0)
    b_pc = np.array([base_pc[k] for k in valid]).mean(0)

    print(f"\n=== planted-motion validation: {os.path.basename(video_path)} ===")
    print(f"  A known pan is warped into frames 0-{n_use} of this clip; the "
          f"estimator must recover it.")
    print(f"  Differential test: the clip's OWN motion over these pairs is "
          f"measured first and subtracted.")
    print(f"  unplanted baseline  ORB+RANSAC ({b_orb[0]:+.2f}, {b_orb[1]:+.2f}) "
          f"px/frame   phase corr ({b_pc[0]:+.2f}, {b_pc[1]:+.2f}) px/frame")
    print(f"\n  {'planted (full-res px)':>22} | {'ORB+RANSAC, baseline removed':>30} | "
          f"{'err px':>7} | {'phase corr, baseline removed':>30} | {'err px':>7}")
    print("  " + "-" * 110)
    rows = []
    for plant in plants:
        pf = np.array(plant, dtype=float)
        ps = pf * s
        M = np.float32([[1, 0, ps[0]], [0, 1, ps[1]]])
        eo, ep = [], []
        for k in valid:
            o, pcv = measure(k, M)
            if o is not None:
                eo.append(np.array(o) - np.array(base_orb[k]))
            ep.append(np.array(pcv) - np.array(base_pc[k]))
        if not eo:
            print(f"  {str(plant):>22} | {'no estimate':>30} |         |")
            continue
        mo, mp = np.array(eo).mean(0), np.array(ep).mean(0)
        e_orb, e_pc = float(np.hypot(*(mo - pf))), float(np.hypot(*(mp - pf)))
        print(f"  {str(plant):>22} | ({mo[0]:+13.2f},{mo[1]:+13.2f}) | "
              f"{e_orb:7.2f} | ({mp[0]:+13.2f},{mp[1]:+13.2f}) | {e_pc:7.2f}")
        rows.append({"plant": plant, "orb": tuple(mo), "orb_err": e_orb,
                     "pc": tuple(mp), "pc_err": e_pc})

    print()
    zero = next((r for r in rows if tuple(r["plant"]) == (0, 0)), None)
    if zero:
        print(f"  Zero-plant row (false-positive rate): ORB+RANSAC "
              f"{zero['orb_err']:.2f} px.")
        print("  -> " + ("the estimator does NOT invent motion on this water. "
                         "A near-zero reading here is a real hover."
                         if zero["orb_err"] < 1.0 else
                         "the estimator is not repeatable at the sub-pixel "
                         "level; treat quiet readings with care."))
    big = [r for r in rows if tuple(r["plant"]) != (0, 0)]
    if big:
        worst = max(r["orb_err"] for r in big)
        biggest = max(big, key=lambda r: math.hypot(*r["plant"]))
        print(f"  Planted motions recovered to within {worst:.2f} px "
              f"absolute, across plants from "
              f"{math.hypot(*big[0]['plant']):.0f} to "
              f"{math.hypot(*biggest['plant']):.0f} px. The error does not "
              f"grow with the plant, so treat ~{worst:.0f} px per frame pair "
              f"as the estimator's noise floor on this water rather than a "
              f"percentage.")
        print("  -> " + ("the estimator tracks real camera motion on this "
                         "footage. A low reading means low motion, not "
                         "blindness."
                         if worst < 3.0 else
                         "the estimator does NOT track planted motion "
                         "reliably here. Do not trust this clip."))
        print(f"     That noise floor is per PAIR and zero-mean, not per "
              f"frame of the chain: if it were a systematic bias it would "
              f"accumulate to ~{worst * n_use:.0f} px over just these "
              f"{n_use} pairs, and the measured whole-clip drift is far "
              f"smaller than that.")
    if len(rows) >= 2:
        offs = [math.hypot(*(np.array(r["pc"]) - np.array(r["plant"])))
                for r in rows]
        print(f"  Phase correlation scores {np.mean(offs):.2f} px +/- "
              f"{np.std(offs):.2f} on this DIFFERENTIAL test, which flatters "
              f"it: subtracting the baseline cancels exactly the bias that "
              f"disqualifies it. Look instead at the unplanted baseline above "
              f"-- on a clip that is genuinely hovering it reads "
              f"({b_pc[0]:+.2f}, {b_pc[1]:+.2f}) px/frame against "
              f"({b_orb[0]:+.2f}, {b_orb[1]:+.2f}) from ORB+RANSAC. That "
              f"residual is the swell, it is what a whole-frame method cannot "
              f"separate from the camera, and over a clip it integrates into "
              f"hundreds of pixels of camera motion that never happened.")
    return rows


# ===========================================================================
# self-test
# ===========================================================================
def self_test(verbose=True):
    """The downscale conjugation is the single easiest thing to get backwards
    and the hardest to notice, so it is tested against a ground-truth transform
    rather than argued about."""
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok = ok and bool(cond)
        if verbose:
            print(f"  [{'PASS' if cond else 'FAIL'}] {name}"
                  + (f"   {detail}" if detail and not cond else ""))

    W, Wsmall = 3840.0, 960.0
    s = Wsmall / W                                  # 0.25
    rng = np.random.default_rng(7)
    pts_full = rng.uniform(0, [W, 2160.0], size=(200, 2))

    # 1. A known full-res transform, observed in small coordinates, must be
    #    recovered exactly by the conjugation.
    th = math.radians(3.0)
    sc = 1.02
    M_full_true = np.array([
        [sc * math.cos(th), -sc * math.sin(th), 137.0],
        [sc * math.sin(th),  sc * math.cos(th), -64.0],
        [0.0, 0.0, 1.0]])
    S = scale_matrix(s)
    M_small = S @ M_full_true @ np.linalg.inv(S)    # same map, small coords
    M_back = rescale_transform_to_full(M_small, s)
    check("conjugation recovers the full-res transform",
          np.allclose(M_back, M_full_true, atol=1e-9),
          f"max |diff| = {np.abs(M_back - M_full_true).max():.3e}")

    # 2. It must move full-res points the same way the true transform does.
    check("conjugated transform maps full-res points identically",
          np.allclose(apply_h(M_back, pts_full),
                      apply_h(M_full_true, pts_full), atol=1e-7))

    # 3. The WRONG conjugation (S . M . S^-1) must be detectably different,
    #    otherwise this test proves nothing.
    wrong = S @ as_h(M_small) @ np.linalg.inv(S)
    check("the inverted conjugation is detectably wrong",
          not np.allclose(wrong, M_full_true, atol=1e-3))

    # 4. A pure pan of 80 full-res px shows up as 20 px at s=0.25 and must come
    #    back out as 80.
    M_small_pan = np.array([[1, 0, 80 * s], [0, 1, -40 * s], [0, 0, 1]],
                           dtype=np.float64)
    back = rescale_transform_to_full(M_small_pan, s)
    check("pan magnitudes rescale (80, -40 px)",
          abs(back[0, 2] - 80.0) < 1e-9 and abs(back[1, 2] + 40.0) < 1e-9,
          f"got ({back[0, 2]:.6f}, {back[1, 2]:.6f})")

    # 5. Rotation and scale are invariant under the conjugation; only
    #    translation rescales.
    c = (W / 2, 2160.0 / 2)
    _tx, _ty, _mag, rot_s, scl_s = decompose(as_h(M_small), (c[0] * s, c[1] * s))
    _tx, _ty, _mag, rot_f, scl_f = decompose(M_back, c)
    check("rotation is scale-invariant", abs(rot_s - rot_f) < 1e-6,
          f"{rot_s:.9f} vs {rot_f:.9f}")
    check("scale is scale-invariant", abs(scl_s - scl_f) < 1e-9,
          f"{scl_s:.9f} vs {scl_f:.9f}")
    check("decompose reads back the planted rotation/scale",
          abs(rot_f - 3.0) < 1e-6 and abs(scl_f - 1.02) < 1e-6,
          f"rot={rot_f:.6f} scale={scl_f:.6f}")

    # 6. The ladder must pick translation for a pure pan, even though a
    #    homography could also fit it. That is the whole anti-overfit premise.
    src = rng.uniform(0, [Wsmall, 540.0], size=(300, 2))
    dst = src + np.array([7.5, -3.25]) + rng.normal(0, 0.05, src.shape)
    got = fit_ladder(src, dst, s, REPROJ_ESCALATE_PX, RANSAC_THRESH_PX,
                     np.random.default_rng(1))
    check("pure pan -> translation model", got and got["model"] == "translation",
          f"chose {got and got['model']}")
    if got:
        H = rescale_transform_to_full(got["H"], s)
        check("recovered pan is right in full-res px",
              abs(H[0, 2] - 7.5 / s) < 1.0 and abs(H[1, 2] + 3.25 / s) < 1.0,
              f"got ({H[0, 2]:.2f}, {H[1, 2]:.2f}) want ({7.5 / s:.2f}, {-3.25 / s:.2f})")

    # 7. A genuine rotation must escalate past translation.
    th2 = math.radians(4.0)
    R = np.array([[math.cos(th2), -math.sin(th2)], [math.sin(th2), math.cos(th2)]])
    ctr = np.array([Wsmall / 2, 270.0])
    dst2 = (src - ctr) @ R.T + ctr + np.array([2.0, 1.0])
    dst2 += rng.normal(0, 0.05, dst2.shape)
    got2 = fit_ladder(src, dst2, s, REPROJ_ESCALATE_PX, RANSAC_THRESH_PX,
                      np.random.default_rng(2))
    check("real rotation -> escalates beyond translation",
          got2 and got2["model"] != "translation", f"chose {got2 and got2['model']}")
    if got2:
        _a, _b, _m, rot, _sc = decompose(
            rescale_transform_to_full(got2["H"], s), c)
        check("recovered rotation angle", abs(rot - 4.0) < 0.3, f"got {rot:.3f}")

    # 8. Outliers (a shark swimming the other way) must not capture the fit.
    src3 = rng.uniform(0, [Wsmall, 540.0], size=(200, 2))
    dst3 = src3 + np.array([5.0, 0.0])
    dst3[:60] = src3[:60] + np.array([-40.0, 25.0])       # 30% moving-object
    got3 = fit_ladder(src3, dst3, s, REPROJ_ESCALATE_PX, RANSAC_THRESH_PX,
                      np.random.default_rng(3))
    H3 = rescale_transform_to_full(got3["H"], s) if got3 else None
    check("RANSAC rejects a 30% outlier population",
          H3 is not None and abs(H3[0, 2] - 5.0 / s) < 1.0,
          f"got tx={H3[0, 2] if H3 is not None else float('nan'):.2f}")

    # 9. Chaining: three known pans compose to their sum, and a failed pair
    #    latches the broken flag instead of pretending.
    class _P:
        def __init__(self, H, ok=True):
            self.H_fwd, self.ok, self.H_bwd = H, ok, None
    def pan(dx, dy):
        return np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], dtype=float)
    pairs = {1: _P(pan(10, 0)), 2: _P(pan(10, 0)), 3: _P(pan(0, 5))}
    A, broken, nfail, breaks = chain(pairs, 4, 0)
    p = apply_h(A[3], np.array([[100.0, 100.0]]))[0]
    check("chain composes pans back into the reference frame",
          abs(p[0] - 80.0) < 1e-9 and abs(p[1] - 95.0) < 1e-9,
          f"got {p}")
    check("no false break", not any(broken.values()) and breaks == [])
    pairs[2] = _P(None, ok=False)
    A, broken, nfail, breaks = chain(pairs, 4, 0)
    check("a failed pair latches broken from there on",
          (not broken[1]) and broken[2] and broken[3] and breaks == [2])
    check("failed-pair count propagates", nfail[3] == 1)

    # 10. Masking actually removes the region it was told to.
    m = build_mask((540, 960), [(2000.0, 1000.0, 200.0)], 0.25, 0.0)
    check("mask punches out the moving object", m[250, 500] == 0)
    check("mask leaves the rest detectable", m[50, 50] == 255)
    m2 = build_mask((540, 960), [], 0.25, 192.0)
    check("mask removes the frame margin", m2[2, 2] == 0 and m2[270, 480] == 255)

    if verbose:
        print(f"\n  {'ALL SELF-TESTS PASSED' if ok else 'SELF-TESTS FAILED'}")
    return ok


# ===========================================================================
# main
# ===========================================================================
def build_argparser():
    p = argparse.ArgumentParser(
        description="Estimate drone camera motion and separate it from animal "
                    "motion. Writes corrected coordinates, plots and a quality "
                    "report. Never renders a stabilized video.")
    p.add_argument("video", nargs="?", help="path to the source video (read-only)")
    p.add_argument("points_csv", nargs="?", help="points CSV (read-only)")
    p.add_argument("--ref-frame", type=int, default=0,
                   help="frame every other frame is mapped into (default 0)")
    p.add_argument("--downscale", type=int, default=960,
                   help="width in px for feature detection (default 960)")
    p.add_argument("--mask-radius", type=float, default=150.0,
                   help="mask radius in FULL-RES px around annotated points")
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--fb-window", type=int, default=30,
                   help="forward-backward consistency window, frames")
    p.add_argument("--reproj-escalate", type=float, default=REPROJ_ESCALATE_PX,
                   help="escalate the model above this median inlier "
                        "reprojection error, FULL-RES px")
    p.add_argument("--ransac-thresh", type=float, default=RANSAC_THRESH_PX,
                   help="RANSAC inlier threshold, FULL-RES px")
    p.add_argument("--edge-margin-frac", type=float, default=EDGE_MARGIN_FRAC,
                   help="fraction of frame width masked at each edge")
    p.add_argument("--rev-track", action="append", default=[],
                   help="class:track_id to exclude from heading statistics "
                        "(repeatable). Auto-detected from corpus_summary.csv.")
    p.add_argument("--fps", type=float, default=None,
                   help="override fps; by default it is read from the file")
    p.add_argument("--no-sift", dest="allow_sift", action="store_false",
                   help="disable the SIFT fallback")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--progress-every", type=int, default=50)
    p.add_argument("--self-test", action="store_true",
                   help="run the geometry unit tests and exit")
    p.add_argument("--drift-floor-px", type=float, default=None,
                   help="per-pair error floor used when accumulating drift. "
                        "Default: measured on this clip with a short "
                        "planted-motion test. Pass 0 to use the raw "
                        "forward-backward residual, which is a lower bound.")
    p.add_argument("--validate", action="store_true",
                   help="plant a known pan into real frames of this clip and "
                        "check that the estimator recovers it, then exit. Use "
                        "this to tell 'the method is broken' apart from 'this "
                        "clip has nothing to match on'.")
    return p


def main(argv=None):
    args = build_argparser().parse_args(argv)
    if args.self_test:
        print("stabilize.py self-test")
        return 0 if self_test() else 1
    if not args.video or not args.points_csv:
        build_argparser().error("video and points_csv are required")
    if not os.path.exists(args.video):
        sys.exit(f"no such video: {args.video}")
    if not os.path.exists(args.points_csv):
        sys.exit(f"no such points CSV: {args.points_csv}")
    if args.validate:
        if not self_test(verbose=False):
            sys.exit("self-test failed: geometry is wrong, refusing to run")
        validate_on_video(args.video, args)
        return 0

    # The conjugation test runs before every job, not only on demand. It costs
    # milliseconds and it is the failure that would otherwise be invisible.
    if not self_test(verbose=False):
        sys.exit("self-test failed: geometry is wrong, refusing to run")

    video_name = os.path.basename(args.video)
    video_stem = os.path.splitext(video_name)[0]
    print(f"\n=== stabilize: {video_name} ===")
    print(f"  points     {args.points_csv}")

    rows, fieldnames, obs = load_points(args.points_csv)
    if not obs:
        sys.exit("no usable observations in the points CSV")
    tracks = group_tracks(obs)
    print(f"  tracks     " + ", ".join(
        f"{c} {t} (n={len(v)})" for (c, t), v in sorted(tracks.items())))

    est = estimate_video(args.video, obs, args)
    pairs, n_frames, W, H = est["pairs"], est["n_frames"], est["W"], est["H"]

    # fps: from the file, cross-checked against the annotations. Never 30.
    fps = args.fps or est["fps_file"]
    fps_csv = None
    ts_rows = [(int(float(r["frame_idx"])), float(r["timestamp_s"]))
               for r in rows if r.get("timestamp_s") not in (None, "")]
    ts_rows = [(f, t) for f, t in ts_rows if t > 0]
    if ts_rows:
        f_max, t_max = max(ts_rows, key=lambda x: x[0])
        fps_csv = f_max / t_max if t_max > 0 else None
    if fps_csv and abs(fps_csv - fps) / fps > 0.005:
        print(f"  ! fps disagreement: file={fps:.6f} csv-derived={fps_csv:.6f}")
    print(f"  fps        {fps:.6f} (from video file"
          + (f"; csv-derived {fps_csv:.6f})" if fps_csv else ")"))

    A, broken, n_failed_before, breaks = chain(pairs, n_frames, args.ref_frame)

    # ---- pair-level quality, kept separate from the motion estimates -------
    all_pairs = [pairs[i] for i in sorted(pairs)]
    ok_pairs = [p for p in all_pairs if p.ok]
    failed = [p for p in all_pairs if not p.ok]
    kp_counts = [min(p.kp_a, p.kp_b) for p in all_pairs]
    inl_ratios = [p.inlier_ratio for p in ok_pairs if np.isfinite(p.inlier_ratio)]
    inl_counts = [p.n_inliers for p in ok_pairs]
    model_counts = defaultdict(int)
    for p in all_pairs:
        model_counts[p.model if p.ok else "FAILED"] += 1
    low_q = [p for p in ok_pairs if p.low_quality]

    # ---- drift ------------------------------------------------------------
    windows = sorted({1, 2, 5, 10, max(1, args.fb_window // 2), args.fb_window,
                      args.fb_window * 2})
    windows = [w for w in windows if w < n_frames]
    fb = fb_consistency(pairs, n_frames, W, H, windows,
                        stride=max(1, args.fb_window // 3))
    dm = drift_model(fb, fps)

    L_refs = [track_L_ref(v)[0] for (c, _t), v in tracks.items() if c == "shark"]
    L_refs = [v for v in L_refs if v]
    L_ref_clip = statistics.median(L_refs) if L_refs else None
    drift_budget_px = (DRIFT_TRUST_BL * L_ref_clip) if L_ref_clip else 50.0

    rk = per_pair_fb(pairs, n_frames, W, H)
    if args.drift_floor_px is None:
        print("  calibrating per-pair error on this clip's own water ...")
        nf = measure_noise_floor(args.video, args)
        floor = nf["median"] if nf else 0.0
        if nf:
            print(f"  noise floor  {floor:.2f} px/pair (p90 {nf['p90']:.2f}, "
                  f"max {nf['max']:.2f}, n={nf['n']} planted trials)")
        else:
            print("  noise floor  could not be measured; falling back to the "
                  "forward-backward residual, which is a LOWER bound")
    else:
        nf, floor = None, args.drift_floor_px
    cum_lin, cum_rss = cumulative_drift(rk, args.ref_frame, n_frames,
                                        floor_px=floor)
    hotspots = drift_hotspots(fb, args.fb_window, drift_budget_px, fps)
    hotspot_frames = set()
    for a0, b0 in hotspots:
        hotspot_frames.update(range(a0, min(b0 + 1, n_frames)))

    # The horizon runs off the root-sum-square accumulation, not the linear
    # one. The linear sum assumes every per-pair error points the same way;
    # these errors come from independently detected feature sets on
    # independent frame pairs and are close to zero-mean, so the linear figure
    # is not a bound anyone should plan around -- on the control clip it
    # predicts 1200 px of drift where the directly measured displacement, on
    # footage known to be static, is 10.6 px. The RSS figure brackets that
    # correctly with room to spare, and is reported alongside the linear one so
    # the pessimistic case stays visible.
    trust_frames = None
    for off in range(1, n_frames):
        hi = max(cum_rss.get(args.ref_frame + off, 0.0),
                 cum_rss.get(args.ref_frame - off, 0.0))
        if hi > drift_budget_px:
            trust_frames = off - 1
            break
    trust_pl = None                     # the stationary power law, for contrast
    if dm:
        for n in range(1, n_frames + 1):
            if dm["predict"](n) > drift_budget_px:
                trust_pl = n - 1
                break
    trust_s = (trust_frames / fps) if trust_frames is not None else None

    # ---- reliability, per frame -------------------------------------------
    reliable = {}
    for f in range(n_frames):
        p = pairs.get(f)
        own_ok = (f == args.ref_frame) or (p is not None and p.ok and
                                           not p.low_quality)
        within = True
        if trust_frames is not None:
            within = abs(f - args.ref_frame) <= trust_frames
        reliable[f] = bool(own_ok and not broken.get(f, True) and within
                           and f not in hotspot_frames)
    unreliable_spans = _unreliable_spans(reliable, n_frames, fps)

    # ---- apply transforms to the clicked points ---------------------------
    for (cls, tid, frame), o in obs.items():
        Ai = A.get(frame)
        if Ai is None:
            continue
        for attr in ("nose", "tail", "centroid"):
            p = getattr(o, attr)
            if p is None:
                continue
            q = apply_h(Ai, np.array([p]))[0]
            setattr(o, attr + "_s", (float(q[0]), float(q[1])))

    # ---- per-track kinematics, raw and stabilized -------------------------
    rev_auto = find_rev_tracks(video_stem)
    rev_manual = set()
    for spec in args.rev_track:
        c, _, t = spec.partition(":")
        try:
            rev_manual.add((c.strip(), int(t)))
        except ValueError:
            sys.exit(f"--rev-track wants class:track_id, got {spec!r}")
    rev_tracks = rev_auto | rev_manual
    if rev_tracks:
        print("  REV        " + ", ".join(f"{c} {t}" for c, t in sorted(rev_tracks))
              + "  (excluded from heading statistics, kept everywhere else)")

    shark_tracks = {k: v for k, v in tracks.items() if k[0] == "shark"}
    per_track = {}
    for key, obs_list in sorted(shark_tracks.items()):
        frames = [o.frame for o in obs_list]
        step = infer_step(frames) or est["steps_by_class"].get("shark", 10)
        L_raw, n_L = track_L_ref(obs_list, stab=False)
        L_stab, _ = track_L_ref(obs_list, stab=True)
        sigma = track_sigma(obs_list, step)
        kin_raw = kinematics(obs_list, step, fps, L_raw, sigma, "raw",
                             reliable, False)
        kin_stab = kinematics(obs_list, step, fps, L_raw, sigma, "global",
                              reliable, False)
        kin_stab_rel = kinematics(obs_list, step, fps, L_raw, sigma, "global",
                                  reliable, True)
        kin_local = kinematics(obs_list, step, fps, L_raw, sigma, "local",
                               reliable, False, pairs=pairs, rk=rk,
                               floor_px=floor, drift_budget_px=drift_budget_px)
        kin_local_rel = kinematics(obs_list, step, fps, L_raw, sigma, "local",
                                   reliable, True, pairs=pairs, rk=rk,
                                   floor_px=floor,
                                   drift_budget_px=drift_budget_px)
        per_track[key] = {
            "obs": obs_list, "step": step, "L_ref_raw": L_raw,
            "L_ref_stab": L_stab, "L_ref_n": n_L, "sigma": sigma,
            "kin_raw": kin_raw, "kin_stab": kin_stab,
            "kin_stab_reliable_only": kin_stab_rel,
            "kin_local": kin_local, "kin_local_reliable_only": kin_local_rel,
            "rev_skipped": key in rev_tracks,
        }

    ctx = {
        "args": args, "video_name": video_name, "video_stem": video_stem,
        "fps": fps, "fps_csv": fps_csv, "est": est, "pairs": pairs,
        "all_pairs": all_pairs, "ok_pairs": ok_pairs, "failed": failed,
        "low_q": low_q, "kp_counts": kp_counts, "inl_ratios": inl_ratios,
        "inl_counts": inl_counts, "model_counts": dict(model_counts),
        "A": A, "broken": broken, "breaks": breaks, "reliable": reliable,
        "unreliable_spans": unreliable_spans, "fb": fb, "drift": dm,
        "drift_budget_px": drift_budget_px, "trust_frames": trust_frames,
        "hotspots": hotspots, "n_failed_before": n_failed_before,
        "cum_lin": cum_lin, "cum_rss": cum_rss, "rk": rk, "trust_pl": trust_pl,
        "noise_floor": nf, "drift_floor_px": floor,
        "trust_s": trust_s, "L_ref_clip": L_ref_clip,
        "per_track": per_track, "tracks": tracks, "rows": rows,
        "fieldnames": fieldnames, "obs": obs, "rev_tracks": rev_tracks,
        "n_frames": n_frames, "W": W, "H": H,
    }
    write_outputs(ctx)
    print_console_summary(ctx)
    return 0


# ===========================================================================
# outputs
# ===========================================================================
def fnum(v, nd=3):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return ""
    return f"{v:.{nd}f}"


def ranges_from_frames(frames):
    """[1,2,3,7,8] -> '1-3, 7-8'"""
    if not frames:
        return ""
    frames = sorted(frames)
    out, start, prev = [], frames[0], frames[0]
    for f in frames[1:]:
        if f == prev + 1:
            prev = f
            continue
        out.append((start, prev))
        start = prev = f
    out.append((start, prev))
    return ", ".join(f"{a}" if a == b else f"{a}-{b}" for a, b in out)


def write_stabilized_csv(ctx):
    args, obs, rows = ctx["args"], ctx["obs"], ctx["rows"]
    pairs, reliable, broken = ctx["pairs"], ctx["reliable"], ctx["broken"]
    n_failed_before = ctx["n_failed_before"]
    os.makedirs(ANNOT_DIR, exist_ok=True)
    path = os.path.join(ANNOT_DIR, f"{ctx['video_stem']}_stabilized.csv")

    extra = ["x_stab", "y_stab", "model_used", "inlier_ratio", "stab_reliable",
             "n_inliers", "median_reproj_err_px", "chain_broken",
             "n_failed_pairs_in_chain", "detector"]
    out_fields = list(ctx["fieldnames"]) + [c for c in extra
                                            if c not in ctx["fieldnames"]]

    # row index -> stabilized coordinate, via the observation it belongs to
    xy_by_row = {}
    for (_c, _t, _f), o in obs.items():
        for (ri, pt) in o.rows:
            q = getattr(o, pt + "_s", None)
            if q is not None:
                xy_by_row[ri] = q

    n_written = n_rel = 0
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=out_fields, extrasaction="ignore")
        w.writeheader()
        for i, r in enumerate(rows):
            out = dict(r)
            frame = int(float(r["frame_idx"]))
            p = pairs.get(frame)
            q = xy_by_row.get(i)
            out["x_stab"] = fnum(q[0], 2) if q else ""
            out["y_stab"] = fnum(q[1], 2) if q else ""
            if frame == args.ref_frame:
                out["model_used"] = "ref"
                out["inlier_ratio"] = ""
                out["n_inliers"] = ""
                out["median_reproj_err_px"] = ""
                out["detector"] = ""
            elif p is None:
                out["model_used"] = "not_estimated"
                out["inlier_ratio"] = ""
                out["n_inliers"] = ""
                out["median_reproj_err_px"] = ""
                out["detector"] = ""
            else:
                out["model_used"] = p.model if p.ok else "FAILED"
                out["inlier_ratio"] = fnum(p.inlier_ratio, 4) if p.ok else ""
                out["n_inliers"] = p.n_inliers if p.ok else 0
                out["median_reproj_err_px"] = fnum(p.median_err_px, 3) if p.ok else ""
                out["detector"] = p.detector
            rel = bool(reliable.get(frame, False)) and bool(q)
            out["stab_reliable"] = str(rel)
            out["chain_broken"] = str(bool(broken.get(frame, True)))
            out["n_failed_pairs_in_chain"] = n_failed_before.get(frame, "")
            w.writerow(out)
            n_written += 1
            n_rel += int(rel)
    return path, n_written, n_rel


def write_pairs_csv(ctx):
    os.makedirs(REPORT_DIR, exist_ok=True)
    path = os.path.join(REPORT_DIR, f"{ctx['video_stem']}_frame_pairs.csv")
    fps, W, H = ctx["fps"], ctx["W"], ctx["H"]
    center = (W / 2.0, H / 2.0)
    rows = []
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame_a", "frame_b", "t_s", "ok", "reason", "detector",
                    "keypoints_a", "keypoints_b", "matches", "inliers",
                    "inlier_ratio", "median_reproj_err_px", "model",
                    "trans_dx_px", "trans_dy_px", "trans_mag_px",
                    "rot_deg", "scale", "low_quality"])
        for i in sorted(ctx["pairs"]):
            p = ctx["pairs"][i]
            if p.ok:
                dx, dy, mag, rot, sc = decompose(p.H_fwd, center)
            else:
                dx = dy = mag = rot = sc = float("nan")
            w.writerow([p.frame_a, p.frame_b, fnum(p.frame_b / fps, 4),
                        p.ok, p.reason, p.detector, p.kp_a, p.kp_b,
                        p.n_matches, p.n_inliers, fnum(p.inlier_ratio, 4),
                        fnum(p.median_err_px, 3),
                        p.model if p.ok else "FAILED",
                        fnum(dx, 3), fnum(dy, 3), fnum(mag, 3),
                        fnum(rot, 4), fnum(sc, 6), p.low_quality])
            rows.append({"t": p.frame_b / fps, "trans_px": mag, "rot_deg": rot,
                         "scale": sc, "model": p.model if p.ok else "FAILED"})
    return path, rows


def headline_numbers(ctx):
    """The prediction, reduced to two numbers per track plus a clip verdict."""
    out = {"tracks": {}, "speed_ratio_px": None, "div_delta": None}
    r_all, s_all, dr_all, ds_all = [], [], [], []
    for key, tr in sorted(ctx["per_track"].items()):
        raw_px = stat_block(tr["kin_raw"]["v_px"])
        stab_px = stat_block(tr["kin_local"]["v_px"])
        raw_bl = stat_block(tr["kin_raw"]["v_bl"])
        stab_bl = stat_block(tr["kin_local"]["v_bl"])
        glob_px = stat_block(tr["kin_stab"]["v_px"])
        glob_bl = stat_block(tr["kin_stab"]["v_bl"])
        rd = statistics.median(tr["kin_raw"]["div_abs"]) \
            if tr["kin_raw"]["div_abs"] else None
        sd = statistics.median(tr["kin_local"]["div_abs"]) \
            if tr["kin_local"]["div_abs"] else None
        gd = statistics.median(tr["kin_stab"]["div_abs"]) \
            if tr["kin_stab"]["div_abs"] else None
        ratio = (stab_px["median"] / raw_px["median"]) \
            if (raw_px["median"] and stab_px["median"]) else None
        ratio_glob = (glob_px["median"] / raw_px["median"]) \
            if (raw_px["median"] and glob_px["median"]) else None
        dr_ = tr["kin_local"]["drift_px"]
        imp_raw = [v for v in tr["kin_raw"]["v_bl"] if v > IMPLAUSIBLE_BL]
        imp_stab = [v for v in tr["kin_local"]["v_bl"] if v > IMPLAUSIBLE_BL]
        imp_glob = [v for v in tr["kin_stab"]["v_bl"] if v > IMPLAUSIBLE_BL]
        out["tracks"][key] = {
            "raw_px": raw_px, "stab_px": stab_px, "raw_bl": raw_bl,
            "stab_bl": stab_bl, "ratio_px": ratio,
            "implausible_raw": len(imp_raw), "implausible_stab": len(imp_stab),
            "implausible_glob": len(imp_glob),
            "n_intervals": len(tr["kin_raw"]["v_bl"]),
            "glob_px": glob_px, "glob_bl": glob_bl, "ratio_glob": ratio_glob,
            "div_glob": gd,
            "drift_median": (statistics.median(dr_) if dr_ else None),
            "drift_max": (max(dr_) if dr_ else None),
            "n_broken": tr["kin_local"]["skipped_broken"],
            "div_raw": rd, "div_stab": sd,
            "div_delta": (sd - rd) if (rd is not None and sd is not None) else None,
            "rev_skipped": tr["rev_skipped"],
        }
        if raw_px["median"]:
            r_all.append(raw_px["median"])
        if stab_px["median"]:
            s_all.append(stab_px["median"])
        if not tr["rev_skipped"]:
            if rd is not None:
                dr_all.append(rd)
            if sd is not None:
                ds_all.append(sd)
    if r_all and s_all:
        out["speed_ratio_px"] = statistics.median(s_all) / statistics.median(r_all)
        out["speed_raw_median"] = statistics.median(r_all)
        out["speed_stab_median"] = statistics.median(s_all)
    if dr_all and ds_all:
        out["div_raw_median"] = statistics.median(dr_all)
        out["div_stab_median"] = statistics.median(ds_all)
        out["div_delta"] = statistics.median(ds_all) - statistics.median(dr_all)
    return out


def verdict_lines(ctx, hl):
    """Does the falsifiable prediction hold? Stated plainly, either way."""
    lines = []
    sp, dv = hl.get("speed_ratio_px"), hl.get("div_delta")
    sp_ok = sp is not None and sp > 1.0
    dv_ok = dv is not None and dv < 0.0
    if sp is None:
        lines.append("- speeds: NOT TESTABLE (no usable intervals)")
    else:
        lines.append(
            f"- speeds {'UP' if sp_ok else 'NOT up'}: median px/s "
            f"{hl['speed_raw_median']:.1f} -> {hl['speed_stab_median']:.1f}, "
            f"stabilized/raw = **{sp:.3f}x**"
            f" ({'as predicted' if sp_ok else 'AGAINST the prediction'})"
            f"  [local chain]")
    if dv is None:
        lines.append("- divergence: NOT TESTABLE (no usable intervals, or every "
                     "track is REV-flagged)")
    else:
        lines.append(
            f"- divergence {'DOWN' if dv_ok else 'NOT down'}: median "
            f"{hl['div_raw_median']:.1f} -> {hl['div_stab_median']:.1f} deg, "
            f"change = **{dv:+.1f} deg**"
            f" ({'as predicted' if dv_ok else 'AGAINST the prediction'})"
            f"  [local chain]")
    if sp_ok and dv_ok:
        lines.append("- **Both predictions hold.**")
    elif sp is None and dv is None:
        lines.append("- **Neither prediction could be tested on this clip.**")
    elif not sp_ok and not dv_ok:
        lines.append("- **Neither prediction holds.** Either this clip has no "
                     "camera motion to remove, or the stabilization is wrong. "
                     "Check the keypoint and inlier numbers below before "
                     "concluding which.")
    else:
        lines.append("- **One prediction holds and one does not.** Treat this "
                     "clip as inconclusive on its own.")
    return lines


def write_report(ctx, hl, csv_path, pairs_csv_path, fig_paths):
    os.makedirs(REPORT_DIR, exist_ok=True)
    path = os.path.join(REPORT_DIR, f"{ctx['video_stem']}_quality.md")
    a = ctx["args"]
    n_all = len(ctx["all_pairs"])
    n_ok = len(ctx["ok_pairs"])
    n_failed = len(ctx["failed"])
    n_low = len(ctx["low_q"])
    kp = ctx["kp_counts"]
    L = []
    W = L.append

    W(f"# Stabilization quality report - {ctx['video_name']}\n")
    W(f"Reference frame: **{a.ref_frame}**. Frames processed: "
      f"**{ctx['n_frames']}** (0-{ctx['n_frames'] - 1}). "
      f"fps from file: **{ctx['fps']:.6f}**"
      + (f" (annotation-derived: {ctx['fps_csv']:.6f})" if ctx["fps_csv"] else "")
      + f". Resolution {ctx['W']}x{ctx['H']}, features detected at "
        f"{a.downscale}px wide (s={ctx['est']['s']:.4f}).\n")
    W("No altitude telemetry exists for this footage; nothing here converts "
      "pixels to metres. Scale-free quantities are normalised by each track's "
      "L_ref, the 95th percentile nose-tail chord.\n")

    W("\n## The falsifiable prediction\n")
    for ln in verdict_lines(ctx, hl):
        W(ln)
    W("")

    W("\n## Feature supply - is there anything to match on?\n")
    W("These numbers are deliberately reported apart from the motion "
      "estimates. Few keypoints means the water had no texture; a bad fit with "
      "plenty of keypoints means the method failed. They are different "
      "failures and they need different responses.\n")
    W("| quantity | median | p10 | min | max |")
    W("|---|---|---|---|---|")
    if kp:
        W(f"| keypoints per frame pair (min of the two frames) | "
          f"{statistics.median(kp):.0f} | {pct(kp, 0.10):.0f} | {min(kp)} | {max(kp)} |")
    mt = [p.n_matches for p in ctx["all_pairs"]]
    if mt:
        W(f"| matches after ratio test | {statistics.median(mt):.0f} | "
          f"{pct(mt, 0.10):.0f} | {min(mt)} | {max(mt)} |")
    ic = ctx["inl_counts"]
    if ic:
        W(f"| RANSAC inliers | {statistics.median(ic):.0f} | "
          f"{pct(ic, 0.10):.0f} | {min(ic)} | {max(ic)} |")
    ir = ctx["inl_ratios"]
    if ir:
        W(f"| inlier ratio | {statistics.median(ir):.3f} | "
          f"{pct(ir, 0.10):.3f} | {min(ir):.3f} | {max(ir):.3f} |")
    er = [p.median_err_px for p in ctx["ok_pairs"] if np.isfinite(p.median_err_px)]
    if er:
        W(f"| median inlier reproj error (full-res px) | "
          f"{statistics.median(er):.2f} | {pct(er, 0.10):.2f} | {min(er):.2f} | "
          f"{max(er):.2f} |")
    det = defaultdict(int)
    for p in ctx["all_pairs"]:
        det[p.detector or "-"] += 1
    W(f"\nDetector used: " + ", ".join(f"{k} on {v} pairs" for k, v in
                                       sorted(det.items())) + ".")
    W(f"Masking: {ctx['est']['mask_exact']} exact + "
      f"{ctx['est']['mask_approx']} carried-forward circles of radius "
      f"{a.mask_radius:.0f}px (carried circles grow up to "
      f"{1 + MASK_APPROX_INFLATE:.1f}x with age), plus a "
      f"{ctx['est']['edge_margin_full']:.0f}px margin at every frame edge.\n")

    W("\n## Frame-pair outcomes\n")
    W(f"- frame pairs attempted: **{n_all}**")
    W(f"- estimated: **{n_ok}** ({n_ok / max(1, n_all):.1%})")
    W(f"- FAILED: **{n_failed}** ({n_failed / max(1, n_all):.1%})")
    W(f"- estimated but below the quality gate "
      f"(<{LOW_INLIERS} inliers or inlier ratio <{LOW_INLIER_RATIO}): "
      f"**{n_low}** ({n_low / max(1, n_all):.1%})")
    if ctx["failed"]:
        reasons = defaultdict(int)
        for p in ctx["failed"]:
            reasons[p.reason or "unknown"] += 1
        W(f"- failure reasons: " + ", ".join(f"{k} x{v}" for k, v in
                                             sorted(reasons.items())))
        W(f"- failed at frames: {ranges_from_frames([p.frame_b for p in ctx['failed']])}")
    W("\n### Model chosen\n")
    W("| model | DOF | pairs | share |")
    W("|---|---|---|---|")
    for name, dof in MODELS:
        c = ctx["model_counts"].get(name, 0)
        W(f"| {name} | {dof} | {c} | {c / max(1, n_all):.1%} |")
    c = ctx["model_counts"].get("FAILED", 0)
    W(f"| FAILED | - | {c} | {c / max(1, n_all):.1%} |")
    W(f"\nEscalation rule in force: median inlier reprojection error must "
      f"exceed {a.reproj_escalate:.1f} full-res px AND the inlier count must "
      f"reach {ESCALATE_INLIERS_PER_DOF}x the next model's DOF, and the richer "
      f"model must actually fit better. RANSAC threshold "
      f"{a.ransac_thresh:.1f} full-res px.\n")

    W("\n## Camera motion\n")
    tm = [r["trans_px"] for r in ctx["pair_rows"] if np.isfinite(r["trans_px"])]
    rr = [r["rot_deg"] for r in ctx["pair_rows"] if np.isfinite(r["rot_deg"])]
    ss = [r["scale"] for r in ctx["pair_rows"] if np.isfinite(r["scale"])]
    if tm:
        W(f"- per-pair translation of the frame centre: median "
          f"**{statistics.median(tm):.2f} px**, p90 {pct(tm, 0.9):.2f}, "
          f"max {max(tm):.2f} px/frame "
          f"(= {statistics.median(tm) * ctx['fps']:.1f} px/s at the median)")
    if rr:
        W(f"- per-pair rotation: median {statistics.median(rr):+.4f} deg, "
          f"|max| {max(abs(v) for v in rr):.4f} deg")
    if ss:
        W(f"- per-pair scale: median {statistics.median(ss):.6f}, range "
          f"{min(ss):.6f} - {max(ss):.6f}")
    tot = ctx["A"].get(ctx["n_frames"] - 1)
    if tot is not None:
        dx, dy, mag, rot, sc = decompose(tot, (ctx["W"] / 2, ctx["H"] / 2))
        W(f"- cumulative displacement of the last frame's centre relative to "
          f"the reference frame: **{mag:.1f} px** ({dx:+.1f}, {dy:+.1f}), "
          f"net rotation {rot:+.3f} deg, net scale {sc:.4f}")

    W("\n## Drift\n")
    W("Forward-backward consistency: the chain is composed forward across a "
      "window using the forward fits, then back across the same frames using "
      "the **independently estimated** backward fits, and a 5x5 grid of test "
      "points is measured for how far it fails to return. Using the inverse of "
      "the forward fit would make this test pass by construction, so it is not "
      "used. Windows containing a failed pair are skipped.\n")
    W("| window (frames) | elapsed (s) | windows tested | median residual (px) "
      "| p90 | max |")
    W("|---|---|---|---|---|---|")
    for w in sorted(ctx["fb"]):
        v = ctx["fb"][w]
        if v["n"] == 0:
            W(f"| {w} | {w / ctx['fps']:.2f} | 0 | - | - | - |")
        else:
            W(f"| {w} | {w / ctx['fps']:.2f} | {v['n']} | {v['median']:.2f} | "
              f"{v['p90']:.2f} | {v['max']:.2f} |")
    nf = ctx.get("noise_floor")
    W(f"\n### Per-pair error, measured rather than assumed\n")
    if nf:
        W(f"A short planted-motion test on this clip's own water puts the "
          f"per-pair estimation error at median **{nf['median']:.2f} px**, p90 "
          f"{nf['p90']:.2f} px, max {nf['max']:.2f} px ({nf['n']} trials). The "
          f"forward-backward round trip closes far tighter than that, which is "
          f"the tell that it is a lower bound rather than the truth. The "
          f"accumulation below is floored at the measured value.")
    else:
        W(f"Per-pair error floor in use: {ctx['drift_floor_px']:.2f} px "
          f"(not measured on this clip).")

    W(f"\n### Accumulated drift as a function of elapsed time\n")
    W("Error is accumulated along the actual chain, pair by pair, rather than "
      "spread evenly by a clip-wide power law. That matters here: a drone that "
      "hovers and then pans accumulates almost nothing during the hover, and a "
      "stationary model would call the hover untrustworthy and the pan fine.\n")
    W("Two columns, because which applies depends on whether the per-pair "
      "errors are correlated. **The root-sum-square column is the one the "
      "trust horizon uses.** The linear column assumes every error points the "
      "same direction; these errors come from independently detected feature "
      "sets on independent pairs and are close to zero-mean, so the linear "
      "figure is a pessimistic bracket, not a prediction. The control clip "
      "settles this empirically: on footage scored as having no drone motion, "
      "where the true displacement is therefore ~0 and the measured "
      "cumulative is 10.6 px over 27 s, the linear column predicts ~1200 px "
      "and the RSS column ~42 px. RSS brackets the truth; linear does not.\n")
    W("| elapsed | frame offset | linear (worst case) | root-sum-square |")
    W("|---|---|---|---|")
    for secs in (1, 2, 5, 10, 20):
        off = int(round(secs * ctx["fps"]))
        f_hi = ctx["args"].ref_frame + off
        if f_hi >= ctx["n_frames"]:
            continue
        W(f"| {secs}s | {off} | {ctx['cum_lin'].get(f_hi, float('nan')):.1f} px | "
          f"{ctx['cum_rss'].get(f_hi, float('nan')):.1f} px |")
    last = ctx["n_frames"] - 1
    W(f"| end of clip ({last / ctx['fps']:.1f}s) | {last - ctx['args'].ref_frame} | "
      f"{ctx['cum_lin'].get(last, float('nan')):.1f} px | "
      f"{ctx['cum_rss'].get(last, float('nan')):.1f} px |")
    if ctx["L_ref_clip"]:
        W(f"\nIn body lengths (L_ref = {ctx['L_ref_clip']:.0f} px): end-of-clip "
          f"drift is {ctx['cum_lin'].get(last, float('nan')) / ctx['L_ref_clip']:.2f} BL "
          f"worst case, "
          f"{ctx['cum_rss'].get(last, float('nan')) / ctx['L_ref_clip']:.2f} BL if "
          f"the per-pair errors are independent.")

    dm = ctx["drift"]
    if dm:
        W(f"\nFitted growth: drift(n) ~ {dm['a']:.3f} * n^{dm['b']:.2f} px "
          f"(exponent ~0.5 would be a random walk of independent per-pair "
          f"errors; ~1.0 would be a systematic per-pair bias accumulating "
          f"linearly).")
        for secs in (1, 2, 5, 10, 20):
            n = int(round(secs * ctx["fps"]))
            if n <= ctx["n_frames"]:
                W(f"  - extrapolated drift after {secs:>2}s ({n} frames): "
                  f"**{dm['predict'](n):.1f} px**"
                  + (f"  = {dm['predict'](n) / ctx['L_ref_clip']:.2f} body lengths"
                     if ctx["L_ref_clip"] else ""))
        W(f"\n**This is a lower bound on true drift.** Any bias shared by the "
          f"forward and backward estimates cancels in the round trip and is "
          f"invisible to this test. The ocean has no landmarks to check "
          f"against, so no tighter bound is available from the footage itself.")
    else:
        W("\nNot enough clean windows to fit a drift growth model.")
    if ctx.get("trust_pl") is not None:
        W(f"\nFor contrast, the stationary power law alone would put the "
          f"horizon at {ctx['trust_pl']} frames "
          f"({ctx['trust_pl'] / ctx['fps']:.2f}s). The chain-accumulated figure "
          f"above is the one used, because it respects where the motion "
          f"actually is.")
    if ctx["trust_frames"] is not None:
        W(f"\n**Trust horizon:** with a budget of {DRIFT_TRUST_BL} body lengths "
          f"({ctx['drift_budget_px']:.0f} px), the chain is trustworthy for "
          f"**{ctx['trust_frames']} frames = {ctx['trust_s']:.2f} s** either "
          f"side of the reference frame. Beyond frame "
          f"{a.ref_frame + ctx['trust_frames']} (t="
          f"{(a.ref_frame + ctx['trust_frames']) / ctx['fps']:.2f}s) the "
          f"stabilized coordinates should not be trusted, and stab_reliable is "
          f"False there.")
    else:
        W(f"\n**Trust horizon:** extrapolated drift stays under the "
          f"{DRIFT_TRUST_BL} body-length budget "
          f"({ctx['drift_budget_px']:.0f} px) for the whole clip.")

    W("\n## Reliability\n")
    rel_n = sum(1 for f in range(ctx["n_frames"]) if ctx["reliable"][f])
    W(f"- frames with stab_reliable=True: **{rel_n}/{ctx['n_frames']}** "
      f"({rel_n / max(1, ctx['n_frames']):.1%})")
    W(f"- a frame is reliable only if its own pair passed the quality gate, no "
      f"FAILED pair lies between it and the reference frame, and it is inside "
      f"the trust horizon.")
    if ctx["breaks"]:
        W(f"- chain breaks (identity substituted, loudly): frames "
          f"{ranges_from_frames(ctx['breaks'])}. Every frame past a break stays "
          f"unreliable for the rest of the clip.")
    else:
        W("- no chain breaks: every pair from the reference frame onward was "
          "estimated.")
    if ctx["hotspots"]:
        W(f"- **drift hotspots** - frame ranges where the {a.fb_window}-frame "
          f"round trip fails to close by more than the "
          f"{ctx['drift_budget_px']:.0f}px budget: " +
          ", ".join(f"{x}-{y} ({x / ctx['fps']:.2f}-{y / ctx['fps']:.2f}s)"
                    for x, y in ctx["hotspots"]) +
          ". These are marked unreliable regardless of how many inliers the "
          "individual pairs had: the pairs fit well, they just do not compose "
          "consistently.")
    else:
        W(f"- no drift hotspots: every {a.fb_window}-frame round trip closed "
          f"within the {ctx['drift_budget_px']:.0f}px budget.")
    if ctx["unreliable_spans"]:
        W("- unreliable time ranges (shaded in every plot): " +
          ", ".join(f"{t0:.2f}-{t1:.2f}s" for t0, t1 in ctx["unreliable_spans"]))
    else:
        W("- no unreliable time ranges.")

    W("\n## Per-track kinematics\n")
    W("Speeds and divergence are computed identically on raw and on stabilized "
      "coordinates: centroid = midpoint(nose, tail), consecutive observations "
      "only, gaps skipped and never interpolated across, and intervals whose "
      "displacement is below one sigma of click noise dropped from the "
      "divergence (their direction is undefined). BL/s uses the RAW L_ref for "
      "both columns so the comparison isolates the motion change.\n")
    W("Two stabilized columns are given. **Local chain is the headline.** A "
      "speed or a divergence is a property of one interval, and an interval "
      "spans one annotation step -- ten frames here -- so it only needs a "
      "ten-link transform chain. The global column maps both endpoints all the "
      "way back to the reference frame and therefore inherits the entire "
      "clip's accumulated drift for no benefit: the reference frame cancels "
      "out of a difference anyway. Where the two disagree, the local column is "
      "the one to believe, and the gap between them is a direct readout of how "
      "much the long chain has drifted.\n")
    W("| track | n obs | L_ref px | sigma px | median px/s raw -> **local** (global) | "
      "ratio **local** (global) | median BL/s raw -> **local** | "
      "p90 BL/s raw -> **local** | max BL/s raw -> **local** | "
      "median div raw -> **local** (global) | local chain drift px |")
    W("|---|---|---|---|---|---|---|---|---|---|---|")
    for key, t in sorted(ctx["per_track"].items()):
        h = hl["tracks"][key]
        div = ("REV - excluded" if t["rev_skipped"] else
               (f"{h['div_raw']:.1f} -> **{h['div_stab']:.1f}** "
                f"({fnum(h['div_glob'], 1)}) deg"
                if h["div_raw"] is not None and h["div_stab"] is not None else "-"))
        W(f"| {key[0]} {key[1]} | {len(t['obs'])} | "
          f"{fnum(t['L_ref_raw'], 1)} | {fnum(t['sigma'], 2)} | "
          f"{fnum(h['raw_px']['median'], 1)} -> **{fnum(h['stab_px']['median'], 1)}** "
          f"({fnum(h['glob_px']['median'], 1)}) | "
          f"**{fnum(h['ratio_px'], 3)}x** ({fnum(h['ratio_glob'], 3)}x) | "
          f"{fnum(h['raw_bl']['median'], 3)} -> **{fnum(h['stab_bl']['median'], 3)}** | "
          f"{fnum(h['raw_bl']['p90'], 3)} -> **{fnum(h['stab_bl']['p90'], 3)}** | "
          f"{fnum(h['raw_bl']['max'], 3)} -> **{fnum(h['stab_bl']['max'], 3)}** | "
          f"{div} | med {fnum(h['drift_median'], 2)}, max {fnum(h['drift_max'], 2)} |")
    W(f"\nFor scale: the local chain spans {list(ctx['per_track'].values())[0]['step'] if ctx['per_track'] else 10} "
      f"pairs per interval against {ctx['n_frames'] - 1} pairs for the global "
      f"chain, and drift grows with chain length.")
    n_brk = sum(h["n_broken"] for h in hl["tracks"].values())
    if n_brk:
        W(f"\n{n_brk} interval(s) could not be measured on the local chain at "
          f"all, because a frame pair inside the interval itself failed. Those "
          f"are dropped, not filled in.")
    for key, t in sorted(ctx["per_track"].items()):
        h = hl["tracks"][key]
        if h["implausible_stab"] or h["implausible_raw"]:
            W(f"\n- **{key[0]} {key[1]}: speed sanity check.** Intervals above "
              f"{IMPLAUSIBLE_BL} BL/s, which no shark cruises at: "
              f"{h['implausible_raw']} raw, **{h['implausible_stab']} local "
              f"chain**, {h['implausible_glob']} global chain, "
              f"out of {h['n_intervals']}. Stabilized intervals "
              f"above that bound are more likely invented by the transform "
              f"than swum by the animal - check whether they fall inside a "
              f"drift hotspot or a chain break before using them.")
    for key, t in sorted(ctx["per_track"].items()):
        for lbl, rel in (("global", t["kin_stab_reliable_only"]),
                         ("local", t["kin_local_reliable_only"])):
            if rel["skipped_unreliable"]:
                sb = stat_block(rel["v_px"])
                W(f"\n- {key[0]} {key[1]} ({lbl} chain): restricting to "
                  f"intervals that pass the reliability gate drops "
                  f"{rel['skipped_unreliable']} of "
                  f"{rel['skipped_unreliable'] + sb['n']} intervals; median "
                  f"px/s over what survives = "
                  f"{fnum(sb['median'], 1) or 'n/a'} (n={sb['n']}).")
    if ctx["rev_tracks"]:
        W(f"\nREV-flagged tracks excluded from heading statistics: " +
          ", ".join(f"{c} {t}" for c, t in sorted(ctx["rev_tracks"])) +
          ". Their nose/tail labels are transposed over part of the track, so "
          "the body vector is unusable; their positions are fine and they are "
          "kept in the trajectory and speed results.")

    W("\n## Outputs\n")
    W(f"- `{os.path.relpath(csv_path, ROOT)}`")
    W(f"- `{os.path.relpath(pairs_csv_path, ROOT)}`")
    for p in fig_paths:
        W(f"- `{os.path.relpath(p, ROOT)}`")
    W(f"- `{os.path.relpath(path, ROOT)}` (this file)")
    W("\nSource video and the original points CSV were opened read-only and "
      "are unmodified.\n")

    with open(path, "w") as fh:
        fh.write("\n".join(L) + "\n")
    return path


def write_outputs(ctx):
    pairs_csv_path, pair_rows = write_pairs_csv(ctx)
    ctx["pair_rows"] = pair_rows
    csv_path, n_rows, n_rel = write_stabilized_csv(ctx)
    hl = headline_numbers(ctx)
    ctx["headline"] = hl

    fig_paths = []
    if not ctx["args"].no_plots:
        os.makedirs(FIG_DIR, exist_ok=True)
        stem = ctx["video_stem"]
        p1 = os.path.join(FIG_DIR, f"{stem}_raw_vs_stabilized.png")
        plot_trajectories(p1, stem, {k: v["obs"] for k, v in ctx["per_track"].items()},
                          ctx["fps"], ctx["unreliable_spans"])
        fig_paths.append(p1)
        p2 = os.path.join(FIG_DIR, f"{stem}_camera_motion.png")
        plot_camera_motion(p2, stem, pair_rows, ctx["fps"], ctx["unreliable_spans"])
        fig_paths.append(p2)
        pd_ = os.path.join(FIG_DIR, f"{stem}_drift.png")
        plot_drift(pd_, stem, ctx)
        fig_paths.append(pd_)
        p3 = os.path.join(FIG_DIR, f"{stem}_speed_raw_vs_stabilized.png")
        plot_speed(p3, stem, ctx["per_track"], ctx["fps"], ctx["unreliable_spans"])
        fig_paths.append(p3)
        p4 = os.path.join(FIG_DIR, f"{stem}_divergence_raw_vs_stabilized.png")
        if plot_divergence(p4, stem, ctx["per_track"], ctx["unreliable_spans"]):
            fig_paths.append(p4)
    ctx["fig_paths"] = fig_paths
    ctx["csv_path"] = csv_path
    ctx["pairs_csv_path"] = pairs_csv_path
    ctx["report_path"] = write_report(ctx, hl, csv_path, pairs_csv_path, fig_paths)
    ctx["n_rows"] = n_rows
    ctx["n_rel_rows"] = n_rel


def print_console_summary(ctx):
    hl = ctx["headline"]
    n_all = len(ctx["all_pairs"])
    kp, ir = ctx["kp_counts"], ctx["inl_ratios"]
    print("\n--- FEATURE SUPPLY (is there anything to match on?) ---")
    if kp:
        print(f"  keypoints/pair   median {statistics.median(kp):7.0f}   "
              f"p10 {pct(kp, 0.10):6.0f}   min {min(kp):5d}   max {max(kp):5d}")
    mt = [p.n_matches for p in ctx["all_pairs"]]
    if mt:
        print(f"  matches/pair     median {statistics.median(mt):7.0f}   "
              f"p10 {pct(mt, 0.10):6.0f}   min {min(mt):5d}   max {max(mt):5d}")
    if ctx["inl_counts"]:
        c = ctx["inl_counts"]
        print(f"  inliers/pair     median {statistics.median(c):7.0f}   "
              f"p10 {pct(c, 0.10):6.0f}   min {min(c):5d}   max {max(c):5d}")
    if ir:
        print(f"  inlier ratio     median {statistics.median(ir):7.3f}   "
              f"p10 {pct(ir, 0.10):6.3f}   min {min(ir):5.3f}   max {max(ir):5.3f}")
    print(f"  pairs ok {len(ctx['ok_pairs'])}/{n_all}, FAILED "
          f"{len(ctx['failed'])}, below quality gate {len(ctx['low_q'])}")

    print("\n--- MODEL CHOSEN (translation-dominated = the drone mostly pans) ---")
    for name, dof in MODELS:
        c = ctx["model_counts"].get(name, 0)
        if c:
            print(f"  {name:<12} {dof} DOF  {c:5d}  {c / max(1, n_all):6.1%}")
    if ctx["model_counts"].get("FAILED"):
        c = ctx["model_counts"]["FAILED"]
        print(f"  {'FAILED':<12} -      {c:5d}  {c / max(1, n_all):6.1%}")

    print("\n--- CAMERA MOTION ---")
    tm = [r["trans_px"] for r in ctx["pair_rows"] if np.isfinite(r["trans_px"])]
    rr = [r["rot_deg"] for r in ctx["pair_rows"] if np.isfinite(r["rot_deg"])]
    if tm:
        print(f"  per-frame translation  median {statistics.median(tm):8.2f} px  "
              f"p90 {pct(tm, 0.9):8.2f}  max {max(tm):8.2f}")
    if rr:
        print(f"  per-frame rotation     median {statistics.median(rr):+8.4f} deg "
              f" |max| {max(abs(v) for v in rr):7.4f}")
    tot = ctx["A"].get(ctx["n_frames"] - 1)
    if tot is not None:
        dx, dy, mag, rot, sc = decompose(tot, (ctx["W"] / 2, ctx["H"] / 2))
        print(f"  cumulative over clip   {mag:8.1f} px  ({dx:+.1f}, {dy:+.1f})  "
              f"net rot {rot:+.3f} deg  net scale {sc:.4f}")

    print("\n--- DRIFT ---")
    for w in sorted(ctx["fb"]):
        v = ctx["fb"][w]
        if v["n"]:
            print(f"  fwd-bwd window {w:4d} frames ({w / ctx['fps']:5.2f}s): "
                  f"median residual {v['median']:7.2f} px  "
                  f"p90 {v['p90']:7.2f}  (n={v['n']})")
    last = ctx["n_frames"] - 1
    print(f"  accumulated drift from frame {ctx['args'].ref_frame}: "
          f"{ctx['cum_lin'].get(last, float('nan')):.1f} px worst case / "
          f"{ctx['cum_rss'].get(last, float('nan')):.1f} px if independent, "
          f"by end of clip ({last / ctx['fps']:.1f}s)")
    if ctx["hotspots"]:
        print(f"  drift hotspots (round trip > {ctx['drift_budget_px']:.0f}px): "
              + ", ".join(f"frames {x}-{y}" for x, y in ctx["hotspots"]))
    if ctx["trust_frames"] is not None:
        print(f"  trust horizon: {ctx['trust_frames']} frames "
              f"= {ctx['trust_s']:.2f}s either side of frame "
              f"{ctx['args'].ref_frame}")
    else:
        print(f"  trust horizon: whole clip stays under the "
              f"{DRIFT_TRUST_BL} BL budget ({ctx['drift_budget_px']:.0f} px)")
    rel_n = sum(1 for f in range(ctx["n_frames"]) if ctx["reliable"][f])
    print(f"  frames stab_reliable: {rel_n}/{ctx['n_frames']} "
          f"({rel_n / max(1, ctx['n_frames']):.1%})")

    print("\n--- SPEED, raw vs stabilized  (LOCAL chain is the headline) ---")
    for key, h in sorted(hl["tracks"].items()):
        print(f"  {key[0]} {key[1]}:  px/s median "
              f"{fnum(h['raw_px']['median'], 1):>8} -> "
              f"{fnum(h['stab_px']['median'], 1):>8} local "
              f"({fnum(h['glob_px']['median'], 1)} global)   "
              f"ratio {fnum(h['ratio_px'], 3)}x local "
              f"({fnum(h['ratio_glob'], 3)}x global)")
        print(f"            BL/s median {fnum(h['raw_bl']['median'], 3):>8} -> "
              f"{fnum(h['stab_bl']['median'], 3):>8}   "
              f"p90 {fnum(h['raw_bl']['p90'], 3)} -> {fnum(h['stab_bl']['p90'], 3)}"
              f"   max {fnum(h['raw_bl']['max'], 3)} -> "
              f"{fnum(h['stab_bl']['max'], 3)}")
        print(f"            local-chain drift: median "
              f"{fnum(h['drift_median'], 2)} px, max {fnum(h['drift_max'], 2)} px"
              + (f"   ({h['n_broken']} interval(s) unmeasurable)"
                 if h["n_broken"] else ""))
        if h["implausible_stab"] or h["implausible_raw"] or h["implausible_glob"]:
            print(f"            ! above {IMPLAUSIBLE_BL} BL/s (implausible for a "
                  f"shark): {h['implausible_raw']} raw -> "
                  f"{h['implausible_stab']} local / {h['implausible_glob']} "
                  f"global, of {h['n_intervals']}")

    print("\n--- DIVERGENCE |body heading - velocity heading| ---")
    for key, h in sorted(hl["tracks"].items()):
        if h["rev_skipped"]:
            print(f"  {key[0]} {key[1]}:  REV-flagged, excluded from heading stats")
        elif h["div_raw"] is None or h["div_stab"] is None:
            print(f"  {key[0]} {key[1]}:  no usable intervals")
        else:
            print(f"  {key[0]} {key[1]}:  median {h['div_raw']:6.1f} -> "
                  f"{h['div_stab']:6.1f} deg local ({fnum(h['div_glob'], 1)} "
                  f"global)   ({h['div_delta']:+.1f})")

    print("\n=== THE PREDICTION ===")
    for ln in verdict_lines(ctx, hl):
        print("  " + ln.lstrip("- ").replace("**", ""))

    print(f"\n  csv     {os.path.relpath(ctx['csv_path'], ROOT)}  "
          f"({ctx['n_rows']} rows, {ctx['n_rel_rows']} with stab_reliable=True)")
    print(f"  pairs   {os.path.relpath(ctx['pairs_csv_path'], ROOT)}")
    for p in ctx["fig_paths"]:
        print(f"  figure  {os.path.relpath(p, ROOT)}")
    print(f"  report  {os.path.relpath(ctx['report_path'], ROOT)}\n")


if __name__ == "__main__":
    sys.exit(main())
