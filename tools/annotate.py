#!/usr/bin/env python3
"""
annotate.py - click object positions across video frames to build ground-truth
trajectories.

Sharks get TWO clicks (nose, then tail), which gives a centroid, a body length
in pixels and a heading. Boards/watercraft/swimmers get ONE click (centroid) on
a coarser frame interval. No boxes are drawn anywhere: the output is points, for
ego-motion work and as SAM 2 point prompts.

Every coordinate written to disk is in ORIGINAL video pixel space (3840x2160 for
this dataset) no matter how the frame is scaled, zoomed or panned on screen.
Integer coordinates are PIXEL CENTRES, the OpenCV/numpy convention: a saved
(x, y) lies inside original pixel (round(x), round(y)). At 1:1 and above, the
pixel drawn on screen is exactly the pixel a click there records.

Usage
-----
  python3 tools/annotate.py <video_path> [--step 10] [--board-step 30]
                            [--start 0] [--force]

  <video_path>    a path, or a bare filename resolved under data/originals/
  --step          shark annotation interval in frames (default 10, ~3 obs/sec)
  --board-step    board annotation interval (default 30); boards are only
                  annotated where frame_idx % board_step == 0
  --start         frame to begin at; default is to resume after the last
                  annotated frame in the CSV, else 0
  --force         annotate a video listed in audit/derived_videos.txt anyway

Keys
----
  left click   place a point            u        undo last point
  s            shark mode               b        board mode, ANONYMOUS (id -1)
  B            board mode, IDENTIFIED   i        id entry (digits, Enter/Esc)
  a            auto-assign next id      0-9      quick-set id
  m            current shark NOT VISIBLE this frame
  x            frame reviewed, NOTHING visible
  e            end current (class, id) - leaves the active roster
  ?            arm the "estimated" flag for the next object
  n / space    next frame               shift+N  force advance (logs a warning)
  p            previous frame           h        help overlay
  + / -        zoom                     arrows   pan       f fit   1 100%
  [ / ]        magnifier power          M        magnifier on/off
  q            quit and save

Output
------
  annotations/<video_name>_points.csv   one row per point or per explicit
                                        "nothing here" statement
  audit/annotation_warnings.csv         forced advances past an incomplete roster
"""
import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from fractions import Fraction

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORIGINALS = os.path.join(ROOT, "data", "originals")
DERIVED = os.path.join(ROOT, "data", "derived")
EXTRACTED = os.path.join(ROOT, "extracted")
AUDIT = os.path.join(ROOT, "audit")
MANIFEST = os.path.join(AUDIT, "derived_videos.txt")
WARNINGS = os.path.join(AUDIT, "annotation_warnings.csv")
ANNOTATIONS = os.path.join(ROOT, "annotations")

CSV_COLUMNS = ["video", "frame_idx", "timestamp_s", "class", "track_id",
               "point_type", "x", "y", "estimated", "frame_width", "frame_height"]

CLASSES = ("shark", "board")
VIEW_W, VIEW_H = 1400, 830
HUD_H = 168

# BGR. Overhead water is green/blue with white glare, so markers avoid green
# and blue entirely and every mark gets a dark halo (see halo_* below).
COL_SHARK = (240, 70, 240)          # nose: magenta
COL_SHARK_TAIL = (245, 235, 80)     # tail: cyan
COL_SHARK_LINE = (0, 255, 255)      # nose->tail: yellow
COL_BOARD = (40, 170, 255)          # anonymous board: orange
COL_BOARD_ID = (255, 160, 90)       # identified board: light blue
COL_EST = (150, 255, 255)           # estimated: pale yellow
COL_HALO = (15, 15, 15)
COL_BG = (26, 28, 33)
COL_TEXT = (225, 228, 235)
COL_DIM = (140, 146, 158)
COL_WARN = (90, 110, 245)
COL_OK = (130, 235, 180)

# arrow keycodes differ by backend: Cocoa vs GTK/Qt
K_LEFT = (63234, 81, 2424832)
K_RIGHT = (63235, 83, 2555904)
K_UP = (63232, 82, 2490368)
K_DOWN = (63233, 84, 2621440)
K_ENTER = (13, 10)


def die(msg, code=1):
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(code)


def fit_viewport():
    """Size the window to the screen's usable area.

    A window taller than the desktop gets scaled down by macOS, and OpenCV then
    maps clicks back up by that factor -- silently breaking the pixel mapping.
    Fitting up front keeps every click honest.
    """
    global VIEW_W, VIEW_H
    sw, sh = 1680, 1000
    try:
        import AppKit
        f = AppKit.NSScreen.mainScreen().visibleFrame()   # excludes menu bar + dock
        sw, sh = int(f.size.width), int(f.size.height)
    except Exception:
        pass
    total_h = min(int(sh * 0.85), 1400)
    VIEW_W = max(640, min(int(sw * 0.85), 1800))
    VIEW_H = max(400, total_h - HUD_H)
    return VIEW_W, VIEW_H


# --------------------------------------------------------------------------
# inputs and guards
# --------------------------------------------------------------------------
def resolve_video(arg):
    """A path, or a bare filename looked up under data/ and extracted/."""
    if os.path.isfile(arg):
        return os.path.abspath(arg)
    hits = []
    for root in (ORIGINALS, DERIVED, EXTRACTED):
        if not os.path.isdir(root):
            continue
        for dp, _dn, fn in os.walk(root):
            for f in fn:
                if f == arg or os.path.splitext(f)[0] == arg:
                    hits.append(os.path.join(dp, f))
        if hits:
            break
    if not hits:
        die(f"video not found: {arg}\n"
            f"       looked in {os.path.relpath(ORIGINALS, ROOT)}/, "
            f"{os.path.relpath(DERIVED, ROOT)}/ and {os.path.relpath(EXTRACTED, ROOT)}/")
    if len(hits) > 1:
        print("warning: multiple matches, using the first:", file=sys.stderr)
        for h in hits:
            print(f"   {os.path.relpath(h, ROOT)}", file=sys.stderr)
    return hits[0]


def load_derived_manifest():
    """Basenames (lowercased) of videos that are renders or trimmed copies."""
    names = set()
    if not os.path.exists(MANIFEST):
        return names
    with open(MANIFEST) as fh:
        for line in fh:
            line = line.split("#", 1)[0].strip()
            if line:
                names.add(line.lower())
    return names


def check_not_derived(path, force):
    base = os.path.basename(path)
    derived = load_derived_manifest()
    listed = base.lower() in derived or os.path.splitext(base)[0].lower() in derived
    if not listed:
        return
    rel = os.path.relpath(MANIFEST, ROOT)
    if force:
        print(f"warning: {base} is listed in {rel} "
              f"(a prior tracking render or trimmed copy) -- annotating anyway "
              f"because --force was given.\n")
        return
    die(f"{base} is listed in {rel} as a derived video -- a prior tracking "
        f"render or a trimmed copy, not raw footage.\n"
        f"       Ground truth belongs on the original clip under "
        f"{os.path.relpath(ORIGINALS, ROOT)}/.\n"
        f"       Pass --force if you really mean to annotate this file.", 2)


def exact_fps(path):
    """The video's true frame rate, as a float, plus how it was obtained.

    NTSC footage is 30000/1001 = 29.970029970..., not 30. Rounding to 30 drifts a
    full frame every ~1000 frames, so the exact rational from the container is
    used when it is available.
    """
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=avg_frame_rate,r_frame_rate",
             "-of", "json", path],
            capture_output=True, text=True, timeout=30)
        if r.returncode == 0:
            st = json.loads(r.stdout)["streams"][0]
            avg = _frac(st.get("avg_frame_rate"))
            nom = _frac(st.get("r_frame_rate"))
            # r_frame_rate carries the exact NTSC rational (den 1001);
            # avg_frame_rate is duration/frames and wobbles in the 8th decimal.
            if nom and avg and abs(float(avg) - float(nom)) / float(nom) < 2e-3:
                return float(nom), f"ffprobe r_frame_rate {nom.numerator}/{nom.denominator}"
            if avg:
                return float(avg), f"ffprobe avg_frame_rate {avg.numerator}/{avg.denominator}"
            if nom:
                return float(nom), f"ffprobe r_frame_rate {nom.numerator}/{nom.denominator}"
    except Exception:
        pass
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    cap.release()
    if fps <= 0:
        die("could not determine the frame rate; pass --fps")
    return float(fps), "opencv CAP_PROP_FPS (ffprobe unavailable)"


def _frac(s):
    try:
        f = Fraction(s)
        return f if f > 0 else None
    except Exception:
        return None


def fmt_ts(sec):
    h = int(sec // 3600)
    m = int(sec % 3600 // 60)
    return f"{h:02d}:{m:02d}:{sec % 60:06.3f}"


# --------------------------------------------------------------------------
# frame access
# --------------------------------------------------------------------------
class Scrubber:
    """Native-resolution frame access. cv2 decodes at full size -- no scaling.

    goto() is frame-exact: it prefers decoding forward (cheap for the small
    steps this tool takes) and verifies the decoder's reported position after
    any seek, because the frame index in the CSV has to be the frame actually
    on screen.
    """

    SEQ_MAX = 90          # decode forward rather than seek within this many frames
    CORRECT_MAX = 240     # forward-correct this far after a seek that undershoots

    def __init__(self, path):
        self.path = path
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise RuntimeError(f"could not open video: {path}")
        self.nframes = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if self.w <= 0 or self.h <= 0:
            raise RuntimeError(f"video reports a {self.w}x{self.h} frame size: {path}")
        self.idx = -1
        self.frame = None
        self.inexact = False      # last goto() did not land on the frame asked for

    def _read1(self):
        ok, f = self.cap.read()
        if not ok or f is None:
            return None
        pos = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        self.idx = pos if pos >= 0 else self.idx + 1
        self.frame = f
        return f

    def goto(self, n):
        n = max(0, min(int(n), max(0, self.nframes - 1)) if self.nframes else max(0, int(n)))
        self.inexact = False
        if n == self.idx and self.frame is not None:
            return self.frame
        if self.idx >= 0 and 0 < n - self.idx <= self.SEQ_MAX:
            while self.idx < n:
                if self._read1() is None:
                    self.inexact = self.idx != n
                    return self.frame
            self.inexact = self.idx != n
            return self.frame
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, n)
        if self._read1() is None:
            self.inexact = True
            return self.frame
        if self.idx > n:                       # overshot: back up and walk in
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, n - 60))
            if self._read1() is None:
                self.inexact = True
                return self.frame
        guard = 0
        while self.idx < n and guard < self.CORRECT_MAX:
            if self._read1() is None:
                break
            guard += 1
        self.inexact = self.idx != n
        return self.frame

    def release(self):
        try:
            self.cap.release()
        except Exception:
            pass


# --------------------------------------------------------------------------
# annotation model
# --------------------------------------------------------------------------
class Obj:
    """One statement about one (class, track_id) on one frame.

    kind is 'obs' (real observation), 'not_visible' (looked, this track was not
    there), 'none_visible' (looked, nothing of any class was there) or
    'track_end'. Points are ORIGINAL-pixel coordinates.
    """

    def __init__(self, cls, track_id, kind, pts=None, estimated=False):
        self.cls = cls
        self.track_id = int(track_id)
        self.kind = kind
        self.pts = list(pts or [])
        self.estimated = bool(estimated)

    def label(self):
        if self.kind == "none_visible":
            return "frame: NOTHING VISIBLE"
        name = f"{self.cls} {self.track_id}" if self.track_id >= 0 else f"{self.cls} anon"
        if self.kind == "not_visible":
            return f"{name}: not visible"
        if self.kind == "track_end":
            return f"{name}: ENDED"
        return name + (" ~est" if self.estimated else "")

    def point_rows(self):
        """(point_type, x, y) tuples for the CSV."""
        if self.kind == "obs" and self.cls == "shark":
            return [("nose", self.pts[0]), ("tail", self.pts[1])]
        if self.kind == "obs":
            return [("centroid", self.pts[0])]
        return [(self.kind, None)]


class Store:
    """The CSV is the annotation state. Rows are grouped by frame in memory.

    Frames are flushed as they are left, so a crash costs at most the frame in
    hand. Re-editing an already-persisted frame rewrites the file atomically
    instead of appending a duplicate.
    """

    def __init__(self, path, video_name, fps, width, height):
        self.path = path
        self.video = video_name
        self.fps = fps
        self.w = width
        self.h = height
        self.frames = {}        # frame_idx -> [Obj]
        self.persisted = set()  # frame indices already on disk
        self.load()

    # ---- io ----
    def load(self):
        if not os.path.exists(self.path):
            return
        with open(self.path, newline="") as fh:
            rows = list(csv.DictReader(fh))
        pend = {}    # (frame, cls, id) -> Obj awaiting its tail
        for r in rows:
            try:
                fi = int(r["frame_idx"])
            except (TypeError, ValueError, KeyError):
                continue
            cls = (r.get("class") or "").strip()
            tid = int(r.get("track_id") or -1)
            pt = (r.get("point_type") or "").strip()
            est = str(r.get("estimated", "")).strip().lower() in ("true", "1", "yes")
            xy = None
            if r.get("x") not in (None, "") and r.get("y") not in (None, ""):
                xy = (float(r["x"]), float(r["y"]))
            objs = self.frames.setdefault(fi, [])
            self.persisted.add(fi)
            if pt == "nose":
                o = Obj(cls, tid, "obs", [xy], est)
                pend[(fi, cls, tid)] = o
                objs.append(o)
            elif pt == "tail":
                o = pend.pop((fi, cls, tid), None)
                if o is not None:
                    o.pts.append(xy)
                    o.estimated = o.estimated or est
                else:                       # tail without a nose: keep it visible
                    objs.append(Obj(cls, tid, "obs", [xy, xy], est))
            elif pt == "centroid":
                objs.append(Obj(cls, tid, "obs", [xy], est))
            elif pt in ("not_visible", "none_visible", "track_end"):
                objs.append(Obj(cls or "all", tid, pt, [], est))
        # a nose with no tail is half an observation; drop it rather than lie
        for (fi, cls, tid), o in pend.items():
            if len(o.pts) < 2 and o in self.frames.get(fi, []):
                self.frames[fi].remove(o)

    def _rows_for(self, fi):
        out = []
        ts = fi / self.fps
        for o in self.frames.get(fi, []):
            for pt, xy in o.point_rows():
                out.append({
                    "video": self.video,
                    "frame_idx": fi,
                    "timestamp_s": f"{ts:.6f}",
                    "class": o.cls,
                    "track_id": o.track_id,
                    "point_type": pt,
                    "x": "" if xy is None else f"{xy[0]:.2f}",
                    "y": "" if xy is None else f"{xy[1]:.2f}",
                    "estimated": "True" if o.estimated else "False",
                    "frame_width": self.w,
                    "frame_height": self.h,
                })
        return out

    def commit(self, fi):
        """Persist one frame. Appends normally; rewrites if it is an edit."""
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        if fi in self.persisted:
            self.rewrite()
            return
        rows = self._rows_for(fi)
        if not rows:
            return
        new = not os.path.exists(self.path)
        with open(self.path, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
            if new:
                w.writeheader()
            w.writerows(rows)
            fh.flush()
            os.fsync(fh.fileno())
        self.persisted.add(fi)

    def rewrite(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
            w.writeheader()
            for fi in sorted(self.frames):
                w.writerows(self._rows_for(fi))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self.path)
        self.persisted = {fi for fi in self.frames if self.frames[fi]}

    # ---- queries ----
    def active_roster(self, before_frame):
        """Shark ids seen strictly before this frame and not explicitly ended."""
        active = set()
        for fi in sorted(self.frames):
            if fi >= before_frame:
                break
            objs = [o for o in self.frames[fi] if o.cls == "shark" and o.track_id >= 0]
            for o in objs:                       # sightings first...
                if o.kind in ("obs", "not_visible"):
                    active.add(o.track_id)
            for o in objs:                       # ...so an end on the same frame wins
                if o.kind == "track_end":
                    active.discard(o.track_id)
        return sorted(active)

    def ids_used(self, cls):
        return {o.track_id for objs in self.frames.values() for o in objs
                if o.cls == cls and o.track_id >= 0}

    def last_frame(self):
        f = [fi for fi, objs in self.frames.items() if objs]
        return max(f) if f else None


def log_forced_advance(video, frame_idx, ts, outstanding):
    os.makedirs(os.path.dirname(WARNINGS), exist_ok=True)
    new = not os.path.exists(WARNINGS)
    with open(WARNINGS, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["video", "frame_idx", "timestamp_s", "outstanding_ids",
                        "reason", "logged_at"])
        w.writerow([video, frame_idx, f"{ts:.6f}",
                    " ".join(str(i) for i in outstanding),
                    "forced advance past incomplete shark roster",
                    time.strftime("%Y-%m-%dT%H:%M:%S")])
        fh.flush()
        os.fsync(fh.fileno())


# --------------------------------------------------------------------------
# view
# --------------------------------------------------------------------------
class Viewer:
    """Maps between screen pixels and ORIGINAL image pixels.

    to_image() is the only path a click takes to the CSV, and render() uses the
    exact inverse affine, so what is drawn and what is stored cannot disagree.
    """

    def __init__(self, img):
        self.set_image(img)
        self.cursor_img = (0.0, 0.0)
        self.cursor_scr = (VIEW_W // 2, VIEW_H // 2)
        self.in_window = False
        self._panning = False
        self._pan_anchor = None
        self._down_seen = False
        self.pending_click = None
        self.mag_on = True
        self.mag_src = 80         # source pixels across the magnifier
        self.mag_zoom = 4.0
        self.fit()

    def set_image(self, img):
        self.img = img
        self.ih, self.iw = img.shape[:2]
        self._img_seq = getattr(self, "_img_seq", 0) + 1
        self._view_key = None
        self._view_cache = None

    # ---- transform ----
    def fit(self):
        self.scale = min(VIEW_W / self.iw, VIEW_H / self.ih)
        self.ox = self.iw / 2 - VIEW_W / (2 * self.scale)
        self.oy = self.ih / 2 - VIEW_H / (2 * self.scale)

    def zoom(self, factor, anchor=None):
        ax, ay = anchor or self.cursor_scr
        ax = min(max(ax, 0), VIEW_W)
        ay = min(max(ay, 0), VIEW_H)
        ix, iy = self.to_image(ax, ay)
        self.scale = max(0.02, min(40.0, self.scale * factor))
        self.ox = ix - ax / self.scale
        self.oy = iy - ay / self.scale

    def zoom_to(self, s):
        ix, iy = self.to_image(VIEW_W / 2, VIEW_H / 2)
        self.scale = s
        self.ox = ix - VIEW_W / (2 * self.scale)
        self.oy = iy - VIEW_H / (2 * self.scale)

    def to_image(self, sx, sy):
        return (self.ox + sx / self.scale, self.oy + sy / self.scale)

    def to_screen(self, ix, iy):
        return ((ix - self.ox) * self.scale, (iy - self.oy) * self.scale)

    def pan(self, dx, dy):
        self.ox += dx / self.scale
        self.oy += dy / self.scale

    def base_view(self):
        key = (self._img_seq, self.scale, self.ox, self.oy, VIEW_W, VIEW_H)
        if key == self._view_key:
            return self._view_cache.copy()      # callers draw on top of it
        view = self._render_base()
        self._view_key, self._view_cache = key, view
        return view.copy()

    def _render_base(self):
        if self.scale >= 1.0:
            return self._exact_view()
        # Shrunk below 1:1 one screen pixel covers several source pixels, so it
        # is a blend by definition -- which is exactly why zoom and the
        # magnifier exist. Blend smoothly; small targets stay visible.
        M = np.array([[self.scale, 0, -self.ox * self.scale],
                      [0, self.scale, -self.oy * self.scale]], dtype=np.float32)
        return cv2.warpAffine(self.img, M, (VIEW_W, VIEW_H), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(18, 20, 24))

    def _exact_view(self):
        """Nearest-neighbour view built from the same float64 arithmetic and the
        same rounding that to_image() uses on a click.

        cv2.warpAffine and cv2.remap quantise the inverse map to fixed point, so
        at a half-pixel boundary they can display a pixel one off from the one a
        click at that spot would name. Measured on real 4K footage that was ~1
        pixel in 1000 -- rare, but it is a disagreement between what is on
        screen and what lands in the CSV, so the transform is done here instead.
        The mapping has no rotation, so it is separable: two 1-D index arrays.
        """
        xs = np.round(self.ox + np.arange(VIEW_W) / self.scale).astype(np.int32)
        ys = np.round(self.oy + np.arange(VIEW_H) / self.scale).astype(np.int32)
        inx = (xs >= 0) & (xs < self.iw)
        iny = (ys >= 0) & (ys < self.ih)
        view = np.full((VIEW_H, VIEW_W, 3), (18, 20, 24), np.uint8)
        if inx.any() and iny.any():
            cx, cy = xs[inx], ys[iny]
            x0, y0 = int(np.argmax(inx)), int(np.argmax(iny))
            # two axis gathers, not one fancy-index: same result, ~8x faster
            view[y0:y0 + cy.size, x0:x0 + cx.size] = \
                self.img.take(cy, axis=0).take(cx, axis=1)
        return view

    # ---- magnifier ----
    def draw_magnifier(self, view):
        """Native-resolution inset around the cursor, for 20-60 px targets."""
        if not self.mag_on or not self.in_window:
            return
        src = max(12, int(self.mag_src))
        panel = int(min(max(src * self.mag_zoom, 160), 460))
        cx, cy = self.cursor_img
        half = src / 2.0
        x0, y0 = int(math.floor(cx - half)), int(math.floor(cy - half))
        crop = np.full((src, src, 3), (18, 20, 24), np.uint8)
        sx0, sy0 = max(0, x0), max(0, y0)
        sx1, sy1 = min(self.iw, x0 + src), min(self.ih, y0 + src)
        if sx1 > sx0 and sy1 > sy0:
            crop[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = self.img[sy0:sy1, sx0:sx1]
        inset = cv2.resize(crop, (panel, panel), interpolation=cv2.INTER_NEAREST)

        # crosshair on the exact source pixel under the cursor
        k = panel / src
        hx = int(round((cx - x0) * k))
        hy = int(round((cy - y0) * k))
        cv2.line(inset, (hx, 0), (hx, panel), (40, 40, 40), 1, cv2.LINE_AA)
        cv2.line(inset, (0, hy), (panel, hy), (40, 40, 40), 1, cv2.LINE_AA)
        for col, th in (((15, 15, 15), 3), ((60, 240, 255), 1)):
            cv2.line(inset, (hx, hy - 12), (hx, hy + 12), col, th, cv2.LINE_AA)
            cv2.line(inset, (hx - 12, hy), (hx + 12, hy), col, th, cv2.LINE_AA)
        cv2.circle(inset, (hx, hy), 2, (60, 240, 255), -1, cv2.LINE_AA)

        pad = 12
        sx, sy = self.cursor_scr
        px = pad if sx > VIEW_W / 2 else VIEW_W - panel - pad
        py = pad if sy > VIEW_H / 2 else VIEW_H - panel - pad
        px, py = int(max(0, px)), int(max(0, py))
        h = min(panel, VIEW_H - py)
        w = min(panel, VIEW_W - px)
        view[py:py + h, px:px + w] = inset[:h, :w]
        cv2.rectangle(view, (px, py), (px + w - 1, py + h - 1), (90, 96, 110), 1)
        cv2.putText(view, f"{self.mag_zoom:.0f}x  {src}px  ({cx:.1f},{cy:.1f})",
                    (px + 6, py + h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (200, 205, 215), 1, cv2.LINE_AA)


def on_mouse(event, x, y, flags, v):
    if event == cv2.EVENT_MOUSEMOVE:
        v.in_window = True
        v.cursor_scr = (x, y)
        v.cursor_img = v.to_image(x, y)
        if v._panning and v._pan_anchor:
            ax, ay = v._pan_anchor
            v.pan(ax - x, ay - y)
            v._pan_anchor = (x, y)
    elif event == cv2.EVENT_LBUTTONDOWN:
        v._down_seen = True
        v.cursor_scr = (x, y)
        v.cursor_img = v.to_image(x, y)
        v.pending_click = v.to_image(x, y)
    elif event == cv2.EVENT_LBUTTONUP:
        if not v._down_seen:            # some backends only report button-up
            v.cursor_scr = (x, y)
            v.cursor_img = v.to_image(x, y)
            v.pending_click = v.to_image(x, y)
        v._down_seen = False
        v._panning, v._pan_anchor = False, None
    elif event == cv2.EVENT_RBUTTONDOWN:
        v._panning, v._pan_anchor = True, (x, y)
    elif event in (cv2.EVENT_RBUTTONUP, cv2.EVENT_MBUTTONUP):
        v._panning, v._pan_anchor = False, None


HELP_LINES = [
    ("left click", "place a point (shark: nose then tail; board: centroid)"),
    ("u", "undo last point"),
    ("s / b / B", "shark mode / board ANONYMOUS (-1) / board IDENTIFIED"),
    ("i", "id entry: type digits, Enter confirms, Esc cancels (ids >= 10 ok)"),
    ("a", "auto-assign the next unused id in the current class"),
    ("0-9", "quick-set id (when not in id entry)"),
    ("m", "mark the CURRENT shark id NOT VISIBLE on this frame"),
    ("x", "frame reviewed, NO objects of any class visible"),
    ("e", "end the current (class, id): it leaves the active roster"),
    ("?", "arm the estimated flag for the next object placed"),
    ("n / space", "next frame (blocked while the shark roster is incomplete)"),
    ("shift+N", "force advance anyway (logged to audit/annotation_warnings.csv)"),
    ("p", "previous frame"),
    ("+ / - / f / z", "zoom in / out / fit to window / 100% (1:1)"),
    ("arrows", "pan while zoomed  (right-drag also pans)"),
    ("[ / ] / M", "magnifier power down / up / toggle"),
    ("h", "close this help"),
    ("q", "quit and save"),
]


# --------------------------------------------------------------------------
# the tool
# --------------------------------------------------------------------------
class Annotator:
    def __init__(self, video, store, scr, fps, step, board_step, start, fps_src):
        self.video = video
        self.name = os.path.basename(video)
        self.store = store
        self.scr = scr
        self.fps = fps
        self.fps_src = fps_src
        self.step = step
        self.board_step = board_step
        self.start = start
        self.frame_idx = start
        self.cls = "shark"
        self.cur_id = {"shark": 0, "board": 0}
        self.board_anon = True
        self.estimated_armed = False
        self.id_mode = False
        self.id_buf = ""
        self.pending_shark = None       # nose placed, waiting on the tail
        self.show_help = False
        self.flash = ""
        self.flash_col = COL_DIM
        self.forced = 0
        img = self.scr.goto(self.frame_idx)
        if img is None:
            raise RuntimeError("could not read any frame from the video")
        self.frame_idx = self.scr.idx
        self.v = Viewer(img)

    # ---- helpers ----
    def say(self, msg, col=COL_DIM):
        self.flash = msg
        self.flash_col = col

    @property
    def objs(self):
        return self.store.frames.setdefault(self.frame_idx, [])

    def is_board_frame(self, fi=None):
        fi = self.frame_idx if fi is None else fi
        return fi % self.board_step == 0

    def timestamp(self, fi=None):
        return (self.frame_idx if fi is None else fi) / self.fps

    def outstanding(self):
        """Active shark ids with nothing said about them on this frame."""
        roster = self.store.active_roster(self.frame_idx)
        if any(o.kind == "none_visible" for o in self.objs):
            return []
        done = {o.track_id for o in self.objs
                if o.cls == "shark" and o.kind in ("obs", "not_visible", "track_end")}
        return [i for i in roster if i not in done]

    def has_obs(self, cls, tid):
        return any(o.cls == cls and o.track_id == tid and o.kind != "none_visible"
                   for o in self.objs if tid >= 0)

    # ---- editing ----
    def place(self, pt):
        if any(o.kind == "none_visible" for o in self.objs):
            self.say("frame is marked 'nothing visible' -- press u to clear it", COL_WARN)
            return
        if self.cls == "board" and not self.is_board_frame():
            self.say(f"frame {self.frame_idx} is not a board frame "
                     f"(board-step {self.board_step})", COL_WARN)
            return
        if self.cls == "shark":
            tid = self.cur_id["shark"]
            if self.pending_shark is None:
                if self.has_obs("shark", tid):
                    self.say(f"shark {tid} already placed on this frame "
                             f"-- press u to redo it", COL_WARN)
                    return
                self.pending_shark = pt
                self.say(f"shark {tid}: nose set, now click the TAIL", COL_OK)
            else:
                o = Obj("shark", tid, "obs", [self.pending_shark, pt],
                        self.estimated_armed)
                self.objs.append(o)
                self.pending_shark = None
                length = math.dist(o.pts[0], o.pts[1])
                self.say(f"shark {tid} placed: {length:.1f} px"
                         + ("  (estimated)" if o.estimated else ""), COL_OK)
                self.estimated_armed = False
        else:
            tid = -1 if self.board_anon else self.cur_id["board"]
            if tid >= 0 and self.has_obs("board", tid):
                self.say(f"board {tid} already placed on this frame", COL_WARN)
                return
            self.objs.append(Obj("board", tid, "obs", [pt], self.estimated_armed))
            self.say(f"board {'anon' if tid < 0 else tid} placed", COL_OK)
            self.estimated_armed = False

    def undo(self):
        if self.pending_shark is not None:
            self.pending_shark = None
            self.say("nose discarded")
        elif self.objs:
            o = self.objs.pop()
            self.say(f"removed {o.label()}")
        else:
            self.say("nothing to undo on this frame")

    def mark_not_visible(self):
        tid = self.cur_id["shark"]
        if tid < 0:
            self.say("set a shark id first (i or 0-9)", COL_WARN)
            return
        if self.has_obs("shark", tid):
            self.say(f"shark {tid} already has an entry on this frame", COL_WARN)
            return
        self.objs.append(Obj("shark", tid, "not_visible"))
        self.say(f"shark {tid}: recorded NOT VISIBLE on this frame", COL_OK)

    def mark_none_visible(self):
        if self.objs or self.pending_shark is not None:
            self.say(f"this frame already has {len(self.objs)} entries "
                     f"-- press u to clear them first", COL_WARN)
            return
        self.objs.append(Obj("all", -1, "none_visible"))
        self.say("frame recorded as reviewed, NOTHING visible", COL_OK)

    def end_track(self):
        tid = self.cur_id[self.cls]
        if self.cls == "board" and self.board_anon:
            self.say("anonymous boards have no track to end", COL_WARN)
            return
        if tid < 0:
            self.say("set an id first (i or 0-9)", COL_WARN)
            return
        if any(o.cls == self.cls and o.track_id == tid and o.kind == "track_end"
               for o in self.objs):
            self.say(f"{self.cls} {tid} is already ended on this frame", COL_WARN)
            return
        self.objs.append(Obj(self.cls, tid, "track_end"))
        self.say(f"{self.cls} {tid} ENDED -- off the active roster", COL_OK)

    def auto_id(self):
        used = set(self.store.ids_used(self.cls))
        used |= {o.track_id for o in self.objs if o.cls == self.cls and o.track_id >= 0}
        i = 0
        while i in used:
            i += 1
        self.cur_id[self.cls] = i
        if self.cls == "board":
            self.board_anon = False
        self.say(f"{self.cls} id -> {i}")

    # ---- navigation ----
    def leave_frame(self):
        if self.pending_shark is not None:
            self.pending_shark = None
        if not self.objs:
            self.store.frames.pop(self.frame_idx, None)
            if self.frame_idx in self.store.persisted:
                self.store.rewrite()
            return
        self.store.commit(self.frame_idx)

    def goto_frame(self, target):
        self.leave_frame()
        img = self.scr.goto(target)
        if img is None:
            self.say("could not decode that frame", COL_WARN)
            return
        self.frame_idx = self.scr.idx
        self.v.set_image(img)
        if self.scr.inexact:
            self.say(f"decoder landed on frame {self.frame_idx}, not {target} "
                     f"-- the CSV records {self.frame_idx}", COL_WARN)

    def advance(self, force=False):
        out = self.outstanding()
        if out and not force:
            self.say("cannot advance: shark " +
                     ", ".join(str(i) for i in out) +
                     " unaccounted (annotate, m = not visible, e = ended, "
                     "or shift+N to force)", COL_WARN)
            return
        if out and force:
            log_forced_advance(self.name, self.frame_idx, self.timestamp(), out)
            self.forced += 1
            print(f"  forced advance at frame {self.frame_idx}, "
                  f"outstanding shark ids: {' '.join(str(i) for i in out)}")
        nxt = self.frame_idx + self.step
        if self.scr.nframes and nxt > self.scr.nframes - 1:
            self.leave_frame()
            self.say("end of video -- press q to quit and save", COL_OK)
            return
        self.goto_frame(nxt)
        if out and force:
            self.say(f"forced past frame {self.frame_idx - self.step} "
                     f"-- logged to audit/annotation_warnings.csv", COL_WARN)

    def back(self):
        if self.frame_idx - self.step < 0:
            self.say("already at the first annotation frame")
            return
        self.goto_frame(self.frame_idx - self.step)

    # ---- rendering ----
    def render(self):
        view = self.v.base_view()
        self.draw_points(view)
        self.v.draw_magnifier(view)
        out = np.vstack([view, np.full((HUD_H, VIEW_W, 3), COL_BG, np.uint8)])
        self.draw_hud(out)
        if self.show_help:
            self.draw_help(out)
        return out

    @staticmethod
    def marker(view, p, col, style, size, thick=1):
        """A marker with a dark halo, so it survives whitecaps and glare."""
        cv2.drawMarker(view, p, COL_HALO, style, size, thick + 2, cv2.LINE_AA)
        cv2.drawMarker(view, p, col, style, size, thick, cv2.LINE_AA)

    @staticmethod
    def label(view, text, org, col, sc=0.5):
        cv2.putText(view, text, org, cv2.FONT_HERSHEY_SIMPLEX, sc, COL_HALO, 3, cv2.LINE_AA)
        cv2.putText(view, text, org, cv2.FONT_HERSHEY_SIMPLEX, sc, col, 1, cv2.LINE_AA)

    def draw_points(self, view):
        F = cv2.FONT_HERSHEY_SIMPLEX
        for o in self.objs:
            if o.kind != "obs":
                continue
            if o.cls == "shark":
                a = self.v.to_screen(*o.pts[0])
                b = self.v.to_screen(*o.pts[1])
                ai = (int(round(a[0])), int(round(a[1])))
                bi = (int(round(b[0])), int(round(b[1])))
                cv2.line(view, ai, bi, COL_HALO, 3, cv2.LINE_AA)
                cv2.line(view, ai, bi,
                         COL_EST if o.estimated else COL_SHARK_LINE, 1, cv2.LINE_AA)
                self.marker(view, ai, COL_SHARK, cv2.MARKER_CROSS, 20)
                cv2.circle(view, ai, 3, COL_SHARK, 1, cv2.LINE_AA)
                self.marker(view, bi, COL_SHARK_TAIL, cv2.MARKER_TILTED_CROSS, 16)
                self.label(view, o.label(), (ai[0] + 10, ai[1] - 10),
                           COL_EST if o.estimated else COL_SHARK)
            else:
                p = self.v.to_screen(*o.pts[0])
                pi = (int(round(p[0])), int(round(p[1])))
                col = COL_BOARD if o.track_id < 0 else COL_BOARD_ID
                self.marker(view, pi, col, cv2.MARKER_DIAMOND, 18)
                cv2.circle(view, pi, 2, col, -1, cv2.LINE_AA)
                self.label(view, o.label(), (pi[0] + 10, pi[1] - 10),
                           COL_EST if o.estimated else col, 0.46)
        if self.pending_shark is not None:
            p = self.v.to_screen(*self.pending_shark)
            pi = (int(round(p[0])), int(round(p[1])))
            self.marker(view, pi, COL_SHARK, cv2.MARKER_CROSS, 22, 2)
            self.label(view, f"shark {self.cur_id['shark']} nose - click TAIL",
                       (pi[0] + 10, pi[1] - 10), COL_SHARK)

    def draw_hud(self, out):
        F = cv2.FONT_HERSHEY_SIMPLEX
        y0 = VIEW_H + 20

        def put(t, x, y, col=COL_TEXT, sc=0.48):
            cv2.putText(out, t, (x, y), F, sc, col, 1, cv2.LINE_AA)

        nf = self.scr.nframes
        total_steps = max(1, (nf - self.start) // self.step) if nf else 0
        done = (self.frame_idx - self.start) // self.step
        put(f"{self.name}", 12, y0, (150, 200, 160))
        put(f"frame {self.frame_idx} of {max(0, nf - 1)}   "
            f"t={fmt_ts(self.timestamp())} ({self.timestamp():.3f}s @ {self.fps:.6f} fps)   "
            f"step {done}/{total_steps}",
            12, y0 + 22, (140, 190, 235))

        board_frame = self.is_board_frame()
        cls_txt = f"class: {self.cls.upper()}"
        if self.cls == "shark":
            cls_txt += f"   id: {self.cur_id['shark']}"
        else:
            cls_txt += "   id: ANON (-1)" if self.board_anon else f"   id: {self.cur_id['board']}"
        if self.id_mode:
            cls_txt += f"   [id entry: {self.id_buf}_  Enter=ok Esc=cancel]"
        put(cls_txt, 12, y0 + 44, COL_OK if self.cls == "shark" else COL_BOARD, 0.52)

        est = "ESTIMATED ARMED (next object)" if self.estimated_armed else "estimated: off"
        put(est, 470, y0 + 44, COL_EST if self.estimated_armed else COL_DIM, 0.52)

        bf = (f"BOARD FRAME (every {self.board_step})" if board_frame
              else f"not a board frame (every {self.board_step}) - board keys off")
        put(bf, 12, y0 + 66, COL_BOARD if board_frame else COL_DIM, 0.46)

        placed = self.summarize_placed()
        put(f"this frame: {placed}", 12, y0 + 88, COL_TEXT, 0.46)

        out_ids = self.outstanding()
        if out_ids:
            put("OUTSTANDING sharks: " + ", ".join(str(i) for i in out_ids)
                + "   (annotate / m / e, or shift+N to force)",
                12, y0 + 110, COL_WARN, 0.5)
        else:
            roster = self.store.active_roster(self.frame_idx)
            put(f"roster complete ({len(roster)} active shark"
                f"{'' if len(roster) == 1 else 's'}) - n/space to advance",
                12, y0 + 110, COL_OK, 0.5)

        if self.flash:
            put(self.flash, 12, y0 + 132, self.flash_col, 0.47)
        else:
            put("h help | s shark  b board-anon  B board-id  i id  a auto-id | "
                "m not-visible  x nothing  e end  ? estimated | u undo | "
                "n next  p prev  q quit", 12, y0 + 132, (118, 124, 136), 0.42)

    def summarize_placed(self):
        if not self.objs and self.pending_shark is None:
            return "nothing placed"
        bits = [o.label() for o in self.objs]
        if self.pending_shark is not None:
            bits.append(f"shark {self.cur_id['shark']} (nose only)")
        return "  |  ".join(bits)

    def draw_help(self, out):
        F = cv2.FONT_HERSHEY_SIMPLEX
        pad = 40
        w = min(VIEW_W - 2 * pad, 900)
        h = min(VIEW_H - 2 * pad, 40 + 26 * len(HELP_LINES))
        x0 = (VIEW_W - w) // 2
        y0 = max(10, (VIEW_H - h) // 2)
        panel = out[y0:y0 + h, x0:x0 + w]
        out[y0:y0 + h, x0:x0 + w] = cv2.addWeighted(
            panel, 0.15, np.full_like(panel, (20, 22, 27)), 0.85, 0)
        cv2.rectangle(out, (x0, y0), (x0 + w - 1, y0 + h - 1), (95, 100, 115), 1)
        y = y0 + 30
        cv2.putText(out, "controls  (h to close)", (x0 + 18, y), F, 0.56,
                    (150, 200, 160), 1, cv2.LINE_AA)
        y += 24
        for key, desc in HELP_LINES:
            if y > y0 + h - 10:
                break
            cv2.putText(out, key, (x0 + 18, y), F, 0.46, (120, 205, 245), 1, cv2.LINE_AA)
            cv2.putText(out, desc, (x0 + 160, y), F, 0.46, COL_TEXT, 1, cv2.LINE_AA)
            y += 24

    # ---- key handling ----
    def handle_key(self, k):
        """Returns False to quit."""
        kk = k & 0xFF
        self.flash = ""

        if self.id_mode:
            if 48 <= kk <= 57:
                self.id_buf += chr(kk)
                return True
            if kk in (8, 127):
                self.id_buf = self.id_buf[:-1]
                return True
            if k in K_ENTER or kk in K_ENTER:
                if self.id_buf:
                    self.cur_id[self.cls] = int(self.id_buf)
                    if self.cls == "board":
                        self.board_anon = False
                    self.say(f"{self.cls} id -> {self.cur_id[self.cls]}", COL_OK)
                self.id_mode, self.id_buf = False, ""
                return True
            if kk == 27:
                self.id_mode, self.id_buf = False, ""
                self.say("id entry cancelled")
                return True
            return True

        if k in K_LEFT:
            self.v.pan(-80, 0)
        elif k in K_RIGHT:
            self.v.pan(80, 0)
        elif k in K_UP:
            self.v.pan(0, -80)
        elif k in K_DOWN:
            self.v.pan(0, 80)
        elif kk == ord('h'):
            self.show_help = not self.show_help
        elif kk == ord('s'):
            self.cls = "shark"
            self.say(f"shark mode, id {self.cur_id['shark']}")
        elif kk == ord('b'):
            if not self.is_board_frame():
                self.say(f"frame {self.frame_idx} is not a board frame "
                         f"(every {self.board_step})", COL_WARN)
            else:
                self.cls, self.board_anon = "board", True
                self.say("board mode, ANONYMOUS (track_id -1)")
        elif kk == ord('B'):
            if not self.is_board_frame():
                self.say(f"frame {self.frame_idx} is not a board frame "
                         f"(every {self.board_step})", COL_WARN)
            else:
                self.cls, self.board_anon = "board", False
                self.say(f"board mode, IDENTIFIED, id {self.cur_id['board']}")
        elif kk == ord('i'):
            self.id_mode, self.id_buf = True, ""
            self.say("type digits, Enter to confirm, Esc to cancel")
        elif kk == ord('a'):
            self.auto_id()
        elif 48 <= kk <= 57:
            self.cur_id[self.cls] = kk - 48
            if self.cls == "board":
                self.board_anon = False
            self.say(f"{self.cls} id -> {self.cur_id[self.cls]}")
        elif kk == ord('m'):
            self.mark_not_visible()
        elif kk == ord('x'):
            self.mark_none_visible()
        elif kk == ord('e'):
            self.end_track()
        elif kk == ord('?') or kk == ord('/'):
            self.estimated_armed = not self.estimated_armed
            self.say("estimated ARMED for the next object" if self.estimated_armed
                     else "estimated flag cleared", COL_EST)
        elif kk == ord('u'):
            self.undo()
        elif kk in (ord('n'), 32):
            self.advance(force=False)
        elif kk == ord('N'):
            self.advance(force=True)
        elif kk == ord('p'):
            self.back()
        elif kk in (ord('+'), ord('=')):
            self.v.zoom(1.25)
        elif kk in (ord('-'), ord('_')):
            self.v.zoom(1 / 1.25)
        elif kk == ord('f'):
            self.v.fit()
        elif kk == ord('z'):
            self.v.zoom_to(1.0)
        elif kk == ord('['):
            self.v.mag_zoom = max(2.0, self.v.mag_zoom - 1)
            self.say(f"magnifier {self.v.mag_zoom:.0f}x")
        elif kk == ord(']'):
            self.v.mag_zoom = min(16.0, self.v.mag_zoom + 1)
            self.say(f"magnifier {self.v.mag_zoom:.0f}x")
        elif kk == ord('M'):
            self.v.mag_on = not self.v.mag_on
        elif kk in (ord('q'), 27):
            return False
        return True

    def run(self, win):
        # The Cocoa backend does not realize the window's content view until the
        # first imshow, and setMouseCallback binds to that view -- attaching
        # before a frame is shown leaves clicks silently unbound.
        cv2.imshow(win, self.render())
        cv2.waitKey(1)
        cv2.setMouseCallback(win, on_mouse, self.v)
        try:
            while True:
                if self.v.pending_click is not None:
                    pt = self.v.pending_click
                    self.v.pending_click = None
                    self.place(pt)
                cv2.imshow(win, self.render())
                k = cv2.waitKeyEx(16)
                if k != -1:
                    if not self.handle_key(k):
                        break
                if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            self.leave_frame()
        return self.forced


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Click shark nose/tail and board centroids across video frames.")
    ap.add_argument("video", help="video path, or a filename under data/originals/")
    ap.add_argument("--step", type=int, default=10,
                    help="shark annotation interval in frames (default 10)")
    ap.add_argument("--board-step", type=int, default=30,
                    help="board annotation interval in frames (default 30)")
    ap.add_argument("--start", type=int, default=None,
                    help="start frame (default: resume after the last annotated frame)")
    ap.add_argument("--force", action="store_true",
                    help="annotate even if the video is listed in audit/derived_videos.txt")
    ap.add_argument("--fps", type=float, default=None,
                    help="override the detected frame rate (rarely needed)")
    ap.add_argument("--viewport", help="window size WxH (default: fitted to the screen)")
    ap.add_argument("--mag-src", type=int, default=80,
                    help="magnifier source window in original px (default 80)")
    ap.add_argument("--mag-zoom", type=float, default=4.0,
                    help="magnifier magnification (default 4)")
    a = ap.parse_args()

    if a.step < 1:
        die("--step must be >= 1")
    if a.board_step < 1:
        die("--board-step must be >= 1")

    path = resolve_video(a.video)
    check_not_derived(path, a.force)

    try:
        scr = Scrubber(path)
    except RuntimeError as e:
        die(f"{e}\n       the file may be truncated, not a video, or in a codec "
            f"OpenCV cannot decode here (try: ffprobe '{path}')", 3)

    fps = a.fps or 0.0
    fps_src = "--fps override"
    if not fps:
        fps, fps_src = exact_fps(path)

    name = os.path.basename(path)
    stem = os.path.splitext(name)[0]
    csv_path = os.path.join(ANNOTATIONS, f"{stem}_points.csv")
    store = Store(csv_path, name, fps, scr.w, scr.h)

    start = a.start
    resumed = False
    if start is None:
        last = store.last_frame()
        start = last + a.step if last is not None else 0
        resumed = last is not None
    if start % a.step:
        snapped = (start // a.step) * a.step
        print(f"note: start frame {start} snapped to {snapped} so that annotation "
              f"frames stay on multiples of --step (board frames need "
              f"frame_idx % {a.board_step} == 0 to ever land).")
        start = snapped
    if scr.nframes:
        start = max(0, min(start, scr.nframes - 1))

    if a.viewport:
        try:
            global VIEW_W, VIEW_H
            w_, h_ = a.viewport.lower().split("x")
            VIEW_W, VIEW_H = int(w_), int(h_)
        except Exception:
            die("--viewport wants WxH, e.g. 1600x900")
    else:
        fit_viewport()

    print(f"video      {os.path.relpath(path, ROOT)}")
    print(f"frame      {scr.w}x{scr.h}, {scr.nframes} frames")
    print(f"fps        {fps:.9f}  ({fps_src})")
    print(f"steps      shark every {a.step} frames, boards every {a.board_step}")
    print(f"csv        {os.path.relpath(csv_path, ROOT)}"
          + (f"  ({sum(len(v) for v in store.frames.values())} objects loaded)"
             if store.frames else "  (new)"))
    if resumed:
        print(f"resuming   last annotated frame {store.last_frame()}, "
              f"starting at {start}")
    roster = store.active_roster(start)
    if roster:
        print(f"roster     active shark ids carried in: "
              f"{', '.join(str(i) for i in roster)}")
    print(f"viewport   {VIEW_W}x{VIEW_H} (+{HUD_H} HUD)")
    print("\npress h in the window for the full key list\n")

    win = f"annotate - {name}"
    try:
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    except cv2.error as e:
        scr.release()
        die(f"no GUI available ({e})", 4)

    try:
        ann = Annotator(path, store, scr, fps, a.step, a.board_step, start, fps_src)
    except RuntimeError as e:
        scr.release()
        die(str(e), 3)
    ann.v.mag_src = max(12, a.mag_src)
    ann.v.mag_zoom = max(1.0, a.mag_zoom)

    forced = 0
    try:
        forced = ann.run(win)
    except KeyboardInterrupt:
        ann.leave_frame()
    finally:
        scr.release()
        cv2.destroyAllWindows()
        for _ in range(4):
            cv2.waitKey(1)

    n_rows = sum(len(store._rows_for(fi)) for fi in store.frames)
    print(f"\nsaved {n_rows} rows across {len(store.frames)} frames -> "
          f"{os.path.relpath(csv_path, ROOT)}")
    if forced:
        print(f"{forced} forced advance(s) logged to "
              f"{os.path.relpath(WARNINGS, ROOT)}")
    print(f"summary:  python3 tools/tracks_to_summary.py "
          f"{os.path.relpath(csv_path, ROOT)}")


if __name__ == "__main__":
    main()
