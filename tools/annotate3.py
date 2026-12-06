#!/usr/bin/env python3
"""
annotate3.py - THREE-POINT shark annotation: nose, dorsal fin tip, tail tip.

Why this exists
---------------
The first pass (tools/annotate.py) took two points per shark every 10th frame.
Between observations the shark moved only 2-4x the click error, so heading and
turning sat below the noise floor. This pass samples every 3rd frame (~10
observations/second at 29.97 fps) and adds a DORSAL FIN point.

The dorsal sits roughly 40% along the body, not at the midpoint. That is the
point: heading measured nose->dorsal uses the rigid anterior body and avoids the
tail's side-to-side swing, which contaminates a nose->tail heading.

Every coordinate written to disk is in ORIGINAL video pixel space (3840x2160
here) no matter how the frame is scaled, zoomed or panned on screen. Integer
coordinates are PIXEL CENTRES, the OpenCV/numpy convention: a saved (x, y) lies
inside original pixel (round(x), round(y)).

Install
-------
Nothing beyond the project's usual stack:
    python3 -m pip install opencv-python numpy
    python3 -m pip install pyobjc-framework-Cocoa    # optional, sizes the window
                                                     # to the real screen on macOS
    brew install ffmpeg                              # optional, for exact NTSC fps
ffprobe is strongly preferred: it yields the exact 30000/1001 rational. Without
it the tool falls back to OpenCV's reported rate. The fps is ALWAYS derived from
the file; nothing is hardcoded.

Usage
-----
  python3 tools/annotate3.py <video_path> [--step 3] [--board-step 30]
                             [--start 0] [--force]

  <video_path>    a path, or a bare filename resolved under data/originals/
  --step          SHARK annotation interval in frames (default 3, ~10 obs/sec)
  --board-step    BOARD annotation interval (default 30); on other frames the
                  board controls are hidden and no board work is expected
  --start         frame to begin at; default resumes after the last annotated
                  frame in the dense CSV, else 0
  --force         annotate a video listed in audit/derived_videos.txt anyway

Preloading the sparse first pass
--------------------------------
annotations/<video>_points.csv is read if present (the two-point pass). Its
clicks are on frames 0,10,20,... while this pass samples 0,3,6,...; the two
agree every 30 frames. On a shared frame the existing nose/tail are drawn in a
DISTINCT style (grey hollow squares, dashed link, "pre" tag) and are carried
into the new output with source="preloaded", so only the dorsal has to be
clicked. Clicking over a carried point overrides it, marks it source="clicked",
and appends a row to audit/annotation_overrides.csv. Press t to hide/show them.

Preloaded "not_visible" / "none_visible" / "track_end" statements are DISPLAYED
but never auto-written: a claim that nothing is there is yours to make, with m,
x or e.

Two independent PER-POINT flags
-------------------------------
  estimated         this point was partly obscured and its position is a best
                    guess. Armed with ?, and it applies to the NEXT POINT
                    CLICKED and to no other. A guessed nose flags the nose row;
                    the dorsal and tail rows are untouched.
  estimated_dorsal  the dorsal fin was not visible (shark deeper, glare, wave)
                    and its point is a guess. Armed with d; it waits for the
                    dorsal to be placed and then flags the dorsal row alone.
They are separate columns and are never conflated, and neither is ever stamped
across the other rows of the observation. A consumer that wants the older
whole-observation behaviour can still get it by OR-ing the flag over an
observation's rows; a consumer that wants the nose-tail chord can now keep an
observation whose dorsal alone was guessed.

  flags_armed       the audit trail, written identically on every row of one
                    observation: which flags fired while it was built, e.g.
                    "estimated:tail|estimated_dorsal". It records the
                    annotator's intent independently of the per-point columns,
                    so this distinction stays recoverable from the file alone.
                    An empty value on a row that has estimated=True marks a row
                    written before this column existed.

Three states that stay distinct
-------------------------------
  1. a real observation            -> nose/dorsal/tail (or centroid) rows
  2. "I looked and saw nothing"    -> an explicit not_visible / none_visible row
  3. a frame never reached         -> no row at all
A frame that only carries preloaded points and got no input from you is treated
as (3) and is not written.

Keys
----
  left click   place the next expected point   u        undo last point
  s            shark mode                      b        board ANONYMOUS (id -1)
  B            board IDENTIFIED                i        id entry (digits/Enter)
  a            auto-assign next id             0-9      quick-set id
  d            arm ESTIMATED-DORSAL            ?        arm ESTIMATED
  m            current shark NOT VISIBLE       x        frame: NOTHING visible
  e            end the current (class, id)     t        preload display on/off
  r            retarget the next click         n/space  next frame
  shift+N      force advance (logged)          p        previous frame
  + / - / f / z  zoom in / out / fit / 1:1     arrows   pan (right-drag too)
  [ / ] / M    magnifier power / toggle        h        help    q  quit and save

Output
------
  annotations/<video>_points_dense.csv   one row per point or per explicit
                                         "nothing here" statement
  audit/annotation_warnings.csv          forced advances past an incomplete roster
  audit/annotation_overrides.csv         preloaded points replaced by a new click

Never written by this tool: annotations/<video>_points.csv, tools/annotate.py.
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
OVERRIDES = os.path.join(AUDIT, "annotation_overrides.csv")
ANNOTATIONS = os.path.join(ROOT, "annotations")

CSV_COLUMNS = ["video", "frame_idx", "timestamp_s", "class", "track_id",
               "point_type", "x", "y", "estimated", "estimated_dorsal",
               "flags_armed", "source", "frame_width", "frame_height"]

# The sparse first pass, read-only.
SPARSE_COLUMNS = ["video", "frame_idx", "timestamp_s", "class", "track_id",
                  "point_type", "x", "y", "estimated",
                  "frame_width", "frame_height"]

CLASSES = ("shark", "board")
SLOTS = ("nose", "dorsal", "tail")      # the enforced click order
SLOT_NEXT_HINT = {"nose": "NOSE", "dorsal": "DORSAL FIN TIP", "tail": "TAIL TIP"}

VIEW_W, VIEW_H = 1400, 790
HUD_H = 212

# BGR. Overhead water is green/blue with white glare, so markers avoid green and
# blue entirely and every mark gets a dark halo (see marker() below).
COL_NOSE = (240, 70, 240)           # magenta
COL_DORSAL = (60, 60, 255)          # red -- rare in this footage, unmissable
COL_TAIL = (245, 235, 80)           # cyan
COL_SHARK_LINE = (0, 255, 255)      # nose->dorsal->tail polyline: yellow
COL_BOARD = (40, 170, 255)          # anonymous board: orange
COL_BOARD_ID = (255, 160, 90)       # identified board: light blue
COL_EST = (150, 255, 255)           # estimated: pale yellow
COL_ESTD = (120, 190, 255)          # estimated dorsal: pale orange
COL_PRE = (205, 200, 195)           # preloaded from the sparse pass: cool grey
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
            f"{os.path.relpath(DERIVED, ROOT)}/ and "
            f"{os.path.relpath(EXTRACTED, ROOT)}/")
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
    used when it is available. Nothing here is hardcoded to 30.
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
def _same_pt(a, b, tol=0.01):
    return a is not None and b is not None and abs(a[0] - b[0]) < tol and abs(a[1] - b[1]) < tol


class Obj:
    """One statement about one (class, track_id) on one frame.

    kind is 'obs' (a real observation), 'not_visible' (looked, this track was
    not there), 'none_visible' (looked, nothing of any class was there) or
    'track_end'.

    An observation holds its points in named SLOTS, each with its own source:
    'clicked' in this session, or 'preloaded' carried from the sparse two-point
    pass. Sharks have nose/dorsal/tail; boards have a single centroid. Points
    are ORIGINAL-pixel coordinates.

    Both flags are PER-POINT and independent. `est` marks the individual
    points that were guessed because they were obscured: a guessed nose flags
    the nose and says nothing about the tail. `est_dorsal` says the dorsal fin
    was not actually visible and its point is a guess; it belongs to the dorsal
    point alone. Neither ever spreads to a point the annotator did not flag.

    `flags_armed` is the audit trail: which flags were armed while this object
    was being built, in the order they fired. It is written to every row of the
    object so that a later reader can always reconstruct the annotator's intent
    even if the per-point columns are ever mis-read again.
    """

    def __init__(self, cls, track_id, kind):
        self.cls = cls
        self.track_id = int(track_id)
        self.kind = kind
        self.pt = {}            # slot -> (x, y) in original pixels
        self.src = {}           # slot -> "clicked" | "preloaded"
        self.est = {}           # slot -> True when THAT point is a guess
        self.est_dorsal = False # the dorsal point specifically is a guess
        self.flags_armed = []   # audit: flags armed while this object was built

    # ---- slots ----
    def slots(self):
        return SLOTS if self.cls == "shark" else ("centroid",)

    def set(self, slot, xy, src):
        """Fill a slot. Returns the (value, source) it displaced, for undo."""
        old, old_src = self.pt.get(slot), self.src.get(slot)
        self.pt[slot] = xy
        self.src[slot] = src
        return old, old_src

    def clear(self, slot):
        self.pt.pop(slot, None)
        self.src.pop(slot, None)
        self.est.pop(slot, None)

    # ---- flags (per-point, never object-wide) ----
    def _armed(self, tag):
        if tag not in self.flags_armed:
            self.flags_armed.append(tag)

    def flag(self, slot):
        """The point in `slot` was guessed. Flags that point and nothing else."""
        self.est[slot] = True
        self._armed(f"estimated:{slot}")

    def flag_dorsal(self):
        """The dorsal fin was not visible. Flags the dorsal point only."""
        self.est_dorsal = True
        self._armed("estimated_dorsal")

    def any_estimated(self):
        return any(self.est.values())

    def est_slots(self):
        return [s for s in self.slots() if self.est.get(s)]

    def filled(self):
        return [s for s in self.slots() if self.pt.get(s) is not None]

    def missing(self):
        return [s for s in self.slots() if self.pt.get(s) is None]

    def complete(self):
        return not self.missing()

    def next_slot(self):
        """The next point expected, in the fixed nose -> dorsal -> tail order."""
        m = self.missing()
        return m[0] if m else None

    def has_clicked(self):
        return any(v == "clicked" for v in self.src.values())

    def all_preloaded(self):
        return bool(self.src) and all(v == "preloaded" for v in self.src.values())

    def body_len(self):
        n, t = self.pt.get("nose"), self.pt.get("tail")
        return math.dist(n, t) if n and t else None

    def dorsal_frac(self):
        """Where the dorsal sits along nose->tail, as a fraction. ~0.4 expected."""
        n, d, t = self.pt.get("nose"), self.pt.get("dorsal"), self.pt.get("tail")
        if not (n and d and t):
            return None
        L = math.dist(n, t)
        if L < 1e-6:
            return None
        # projection of nose->dorsal onto nose->tail
        return ((d[0] - n[0]) * (t[0] - n[0]) + (d[1] - n[1]) * (t[1] - n[1])) / (L * L)

    # ---- presentation ----
    def name(self):
        return (f"{self.cls} {self.track_id}" if self.track_id >= 0
                else f"{self.cls} anon")

    def label(self):
        if self.kind == "none_visible":
            return "frame: NOTHING VISIBLE"
        if self.kind == "not_visible":
            return f"{self.name()}: not visible"
        if self.kind == "track_end":
            return f"{self.name()}: ENDED"
        tag = self.name()
        if self.cls == "shark":
            got = "".join(s[0] for s in SLOTS if self.pt.get(s) is not None)
            tag += f" [{got or '-'}]" if not self.complete() else ""
        if self.all_preloaded():
            tag += " pre"
        if self.est:
            tag += " ~est[" + "".join(s[0] for s in self.est_slots()) + "]"
        if self.est_dorsal:
            tag += " ~dors"
        return tag

    # ---- io ----
    def point_rows(self):
        """(point_type, xy, source) tuples for the CSV, in canonical order."""
        if self.kind != "obs":
            return [(self.kind, None, "clicked")]
        return [(s, self.pt[s], self.src.get(s, "clicked"))
                for s in self.slots() if self.pt.get(s) is not None]


class Preload:
    """The sparse two-point pass, read-only.

    Its frames are 0,10,20,... while this pass samples 0,3,6,...; they coincide
    every lcm(step, 10) frames. Only observations are carried into the new
    output. not_visible / none_visible / track_end statements are shown but
    never auto-written -- a claim that nothing is there is the annotator's to
    make, so states (2) and (3) stay honest.
    """

    def __init__(self, path):
        self.path = path
        self.exists = bool(path) and os.path.exists(path)
        self.frames = {}        # frame_idx -> [Obj]
        self.n_rows = 0
        self.ids = set()
        if self.exists:
            self.load()

    def load(self):
        try:
            with open(self.path, newline="") as fh:
                rows = list(csv.DictReader(fh))
        except OSError as e:
            print(f"warning: could not read the sparse pass at "
                  f"{os.path.relpath(self.path, ROOT)}: {e}", file=sys.stderr)
            self.exists = False
            return
        pend = {}
        for r in rows:
            try:
                fi = int(r["frame_idx"])
            except (TypeError, ValueError, KeyError):
                continue
            self.n_rows += 1
            cls = (r.get("class") or "").strip()
            tid = int(float(r.get("track_id") or -1))
            pt = (r.get("point_type") or "").strip()
            est = str(r.get("estimated", "")).strip().lower() in ("true", "1", "yes")
            xy = None
            if r.get("x") not in (None, "") and r.get("y") not in (None, ""):
                try:
                    xy = (float(r["x"]), float(r["y"]))
                except ValueError:
                    xy = None
            objs = self.frames.setdefault(fi, [])
            if cls == "shark" and tid >= 0:
                self.ids.add(tid)
            if pt in ("nose", "tail") and xy is not None:
                key = (fi, cls, tid)
                o = pend.get(key)
                if o is None or o.pt.get(pt) is not None:
                    o = Obj(cls, tid, "obs")
                    pend[key] = o
                    objs.append(o)
                o.set(pt, xy, "preloaded")
                if est:
                    o.flag(pt)          # the sparse flag belongs to THIS point
            elif pt == "centroid" and xy is not None:
                o = Obj(cls, tid, "obs")
                o.set("centroid", xy, "preloaded")
                if est:
                    o.flag("centroid")
                objs.append(o)
            elif pt in ("not_visible", "none_visible", "track_end"):
                objs.append(Obj(cls or "all", tid, pt))

    def on(self, fi):
        return self.frames.get(fi, [])

    def overlap_frames(self, step, start=0):
        """Frames where the sparse pass and this pass's sampling coincide."""
        return sorted(fi for fi in self.frames
                      if fi >= start and fi % step == 0 and self.frames[fi])


class Store:
    """The dense CSV is the annotation state. Rows are grouped by frame in memory.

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
        shark = {}     # (frame, cls, tid) -> Obj, so nose/dorsal/tail regroup
        for r in rows:
            try:
                fi = int(r["frame_idx"])
            except (TypeError, ValueError, KeyError):
                continue
            cls = (r.get("class") or "").strip()
            tid = int(float(r.get("track_id") or -1))
            pt = (r.get("point_type") or "").strip()
            est = str(r.get("estimated", "")).strip().lower() in ("true", "1", "yes")
            estd = str(r.get("estimated_dorsal", "")).strip().lower() in ("true", "1", "yes")
            armed = [t for t in (r.get("flags_armed") or "").split("|") if t]
            src = (r.get("source") or "clicked").strip() or "clicked"
            xy = None
            if r.get("x") not in (None, "") and r.get("y") not in (None, ""):
                try:
                    xy = (float(r["x"]), float(r["y"]))
                except ValueError:
                    xy = None
            objs = self.frames.setdefault(fi, [])
            self.persisted.add(fi)
            # Flags are read back exactly as written, per point. Rows from
            # before flags_armed existed carried an object-wide stamp; they are
            # left as they are rather than second-guessed, and flags_armed is
            # empty for them, which is itself the signal that they predate it.
            if pt in SLOTS and xy is not None:
                key = (fi, cls, tid)
                o = shark.get(key)
                if o is None:
                    o = Obj(cls, tid, "obs")
                    shark[key] = o
                    objs.append(o)
                o.set(pt, xy, src)
                if est:
                    o.est[pt] = True
                if estd and pt == "dorsal":
                    o.est_dorsal = True
                for t in armed:
                    o._armed(t)
            elif pt == "centroid" and xy is not None:
                # boards are one point each; anonymous ones must not collapse
                o = Obj(cls, tid, "obs")
                o.set("centroid", xy, src)
                if est:
                    o.est["centroid"] = True
                for t in armed:
                    o._armed(t)
                objs.append(o)
            elif pt in ("not_visible", "none_visible", "track_end"):
                objs.append(Obj(cls or "all", tid, pt))
        # Unlike the sparse pass, a partial shark is kept: nose+tail carried
        # from the preload with the dorsal still to come is a real, meaningful
        # intermediate state, and `source` says exactly where each point is from.

    def _rows_for(self, fi):
        out = []
        ts = fi / self.fps
        for o in self.frames.get(fi, []):
            for pt, xy, src in o.point_rows():
                out.append({
                    "video": self.video,
                    "frame_idx": fi,
                    "timestamp_s": f"{ts:.6f}",
                    "class": o.cls,
                    "track_id": o.track_id,
                    "point_type": pt,
                    "x": "" if xy is None else f"{xy[0]:.2f}",
                    "y": "" if xy is None else f"{xy[1]:.2f}",
                    # PER-POINT. `estimated` is true only on the row whose own
                    # point was guessed; `estimated_dorsal` only on the dorsal
                    # row. Neither is ever stamped across the other two rows.
                    "estimated": "True" if o.est.get(pt) else "False",
                    "estimated_dorsal": ("True" if (pt == "dorsal" and o.est_dorsal)
                                         else "False"),
                    "flags_armed": "|".join(o.flags_armed),
                    "source": src,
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

    def drop(self, fi):
        """Forget a frame, on disk too if it ever got there."""
        self.frames.pop(fi, None)
        if fi in self.persisted:
            self.rewrite()

    # ---- queries ----
    def active_roster(self, before_frame):
        """Shark ids seen strictly before this frame and not explicitly ended.

        Built from THIS pass only. Ids that exist solely in the sparse preload
        are reported separately in the HUD rather than made mandatory, so an old
        track that quietly stopped cannot haunt the roster forever.
        """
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

    def counts(self):
        rows = sum(len(self._rows_for(fi)) for fi in self.frames)
        dors = sum(1 for objs in self.frames.values() for o in objs
                   if o.cls == "shark" and o.pt.get("dorsal") is not None)
        return rows, dors


def _append_csv(path, header, row):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(header)
        w.writerow(row)
        fh.flush()
        os.fsync(fh.fileno())


def log_forced_advance(video, frame_idx, ts, outstanding):
    _append_csv(
        WARNINGS,
        ["video", "frame_idx", "timestamp_s", "outstanding_ids", "reason", "logged_at"],
        [video, frame_idx, f"{ts:.6f}",
         " ".join(f"{tid}:{why}" for tid, why in outstanding),
         "forced advance past incomplete shark roster",
         time.strftime("%Y-%m-%dT%H:%M:%S")])


def log_override(video, frame_idx, ts, cls, tid, slot, old, new):
    """A preloaded point from the sparse pass replaced by a fresh click."""
    _append_csv(
        OVERRIDES,
        ["video", "frame_idx", "timestamp_s", "class", "track_id", "point_type",
         "old_x", "old_y", "new_x", "new_y", "moved_px", "logged_at"],
        [video, frame_idx, f"{ts:.6f}", cls, tid, slot,
         f"{old[0]:.2f}", f"{old[1]:.2f}", f"{new[0]:.2f}", f"{new[1]:.2f}",
         f"{math.dist(old, new):.2f}", time.strftime("%Y-%m-%dT%H:%M:%S")])


# --------------------------------------------------------------------------
# view
# --------------------------------------------------------------------------
class Viewer:
    """Maps between screen pixels and ORIGINAL image pixels.

    to_image() is the only path a click takes to the CSV, and render() uses the
    exact inverse affine, so what is drawn and what is stored cannot disagree.
    Zoom and pan change self.scale/self.ox/self.oy and nothing else: the stored
    coordinate is never a function of the display state.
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
        self.mag_panel = 220      # inset size on screen, in screen px
        self.mag_zoom = 4.0       # 4-8x is the useful range for 20-60 px sharks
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
        """Native-resolution inset around the cursor, for 20-60 px targets.

        The panel is ~220x220 screen px; at 4-8x that is a 55x27 source-pixel
        window, roughly one shark across. Nearest-neighbour, so a source pixel
        stays a hard square and the crosshair sits on the exact pixel a click
        would record.
        """
        if not self.mag_on or not self.in_window:
            return
        panel = int(min(max(self.mag_panel, 120), 520))
        src = max(8, int(round(panel / max(1.0, self.mag_zoom))))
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
        cv2.putText(view, f"{self.mag_zoom:.0f}x  {src}px src  ({cx:.1f},{cy:.1f})",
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
    ("left click", "place the next expected point (shark: NOSE, DORSAL, TAIL in order)"),
    ("u", "undo the last point (also clears a carried preloaded point)"),
    ("r", "retarget: send the next click to nose / dorsal / tail explicitly"),
    ("s / b / B", "shark / board ANONYMOUS (-1) / board IDENTIFIED (current id)"),
    ("i", "id entry: type digits, Enter confirms, Esc cancels (ids >= 10 ok)"),
    ("a", "auto-assign the next unused id in the current class"),
    ("0-9", "quick-set id (when not in id entry)"),
    ("d", "arm ESTIMATED-DORSAL for the next shark (fin not actually visible)"),
    ("?", "arm the general ESTIMATED flag (nose or tail partly obscured)"),
    ("m", "mark the CURRENT shark id NOT VISIBLE on this frame"),
    ("x", "frame reviewed, NO objects of any class visible"),
    ("e", "end the current (class, id): it leaves the active roster"),
    ("t", "show / hide the preloaded sparse annotations"),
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
    def __init__(self, video, store, preload, scr, fps, step, board_step, start,
                 fps_src):
        self.video = video
        self.name = os.path.basename(video)
        self.store = store
        self.preload = preload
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
        self.est_dorsal_armed = False
        self.id_mode = False
        self.id_buf = ""
        self.target_slot = None      # explicit override target, set with r
        self.show_preload = True
        self.show_help = False
        self.hist = []               # per-frame undo stack
        self.flash = ""
        self.flash_col = COL_DIM
        self.forced = 0
        self.overrides = 0
        img = self.scr.goto(self.frame_idx)
        if img is None:
            raise RuntimeError("could not read any frame from the video")
        self.frame_idx = self.scr.idx
        self.v = Viewer(img)
        self.enter_frame()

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

    def entry_for(self, cls, tid):
        if tid < 0:
            return None
        return next((o for o in self.objs
                     if o.cls == cls and o.track_id == tid and o.kind != "none_visible"),
                    None)

    def frame_blocked(self):
        return any(o.kind == "none_visible" for o in self.objs)

    # ---- preload ----
    def seed_from_preload(self):
        """Carry the sparse pass's observations onto this frame, once.

        Only observations are carried, and only where this pass has nothing for
        that object yet -- so re-entering a frame never duplicates, and a point
        already overridden by a click is left alone.
        """
        pre = self.preload.on(self.frame_idx)
        if not pre:
            return
        objs = self.objs
        added = 0
        for p in pre:
            if p.kind != "obs":
                continue                       # statements are the annotator's to make
            if p.cls == "board":
                if not self.is_board_frame():
                    continue
                c = p.pt.get("centroid")
                if c is None:
                    continue
                if any(o.cls == "board" and o.kind == "obs"
                       and _same_pt(o.pt.get("centroid"), c) for o in objs):
                    continue
                o = Obj("board", p.track_id, "obs")
                o.set("centroid", c, "preloaded")
                if p.est.get("centroid"):
                    o.flag("centroid")
                objs.append(o)
                added += 1
            else:
                if any(o.cls == "shark" and o.track_id == p.track_id for o in objs):
                    continue
                o = Obj("shark", p.track_id, "obs")
                for s in ("nose", "tail"):
                    if p.pt.get(s) is not None:
                        o.set(s, p.pt[s], "preloaded")
                        if p.est.get(s):
                            o.flag(s)   # carry the sparse flag point-for-point
                if not o.filled():
                    continue
                objs.append(o)
                added += 1
        if added:
            self.say(f"carried {added} preloaded object(s) from the sparse pass "
                     f"-- add the DORSAL", COL_PRE)

    def preload_statements(self):
        """Sparse not_visible / none_visible / track_end notes for this frame."""
        return [p for p in self.preload.on(self.frame_idx) if p.kind != "obs"]

    # ---- editing ----
    def place(self, pt):
        if self.frame_blocked():
            self.say("frame is marked 'nothing visible' -- press u to clear it",
                     COL_WARN)
            return
        if self.cls == "board":
            self.place_board(pt)
        else:
            self.place_shark(pt)

    def place_board(self, pt):
        if not self.is_board_frame():
            self.say(f"frame {self.frame_idx} is not a board frame "
                     f"(board-step {self.board_step})", COL_WARN)
            return
        tid = -1 if self.board_anon else self.cur_id["board"]
        if tid >= 0 and self.entry_for("board", tid) is not None:
            self.say(f"board {tid} already placed on this frame -- u to redo it",
                     COL_WARN)
            return
        o = Obj("board", tid, "obs")
        o.set("centroid", pt, "clicked")
        self.objs.append(o)
        if self.estimated_armed:
            o.flag("centroid")
            self.estimated_armed = False
        self.hist.append({"obj": o, "slot": "centroid", "old": None,
                          "old_src": None, "created": True})
        self.say(f"board {'anon' if tid < 0 else tid} placed", COL_OK)

    def place_shark(self, pt):
        tid = self.cur_id["shark"]
        if tid < 0:
            self.say("set a shark id first (i or 0-9)", COL_WARN)
            return
        ex = self.entry_for("shark", tid)
        if ex is not None and ex.kind != "obs":
            self.say(f"shark {tid} is marked '{ex.kind}' on this frame "
                     f"-- press u to clear that first", COL_WARN)
            return
        created = ex is None
        o = ex if ex is not None else Obj("shark", tid, "obs")
        slot = self.target_slot or o.next_slot()
        if slot is None:
            self.say(f"shark {tid} already has all three points "
                     f"-- u to undo, or r to retarget a point", COL_WARN)
            return
        if created:
            self.objs.append(o)
        old, old_src = o.set(slot, pt, "clicked")
        self.hist.append({"obj": o, "slot": slot, "old": old,
                          "old_src": old_src, "created": created})
        # Flags attach to the POINT just clicked, never to the observation.
        # `estimated` lands on this slot alone. `estimated_dorsal` is about the
        # dorsal fin by definition, so it waits for the dorsal to exist rather
        # than being consumed by whichever click happens to come next.
        if self.estimated_armed:
            o.flag(slot)
            self.estimated_armed = False
        if self.est_dorsal_armed and (slot == "dorsal"
                                      or o.pt.get("dorsal") is not None):
            o.flag_dorsal()
            self.est_dorsal_armed = False
        if old is not None and old_src == "preloaded":
            log_override(self.name, self.frame_idx, self.timestamp(),
                         "shark", tid, slot, old, pt)
            self.overrides += 1
            self.say(f"shark {tid} {slot}: OVERRODE the preloaded point "
                     f"({math.dist(old, pt):.1f} px away) -- logged", COL_PRE)
        elif old is not None:
            self.say(f"shark {tid} {slot} moved {math.dist(old, pt):.1f} px", COL_OK)
        else:
            self.report_placement(o, slot)
        self.target_slot = None

    def report_placement(self, o, slot):
        nxt = o.next_slot()
        if nxt:
            self.say(f"shark {o.track_id}: {slot} set, now click the "
                     f"{SLOT_NEXT_HINT[nxt]}", COL_OK)
            return
        bits = []
        L = o.body_len()
        if L:
            bits.append(f"{L:.1f} px long")
        fr = o.dorsal_frac()
        if fr is not None:
            bits.append(f"dorsal at {fr * 100:.0f}% of body")
        tags = []
        if o.est:
            tags.append("estimated: " + ", ".join(o.est_slots()))
        if o.est_dorsal:
            tags.append("estimated dorsal")
        self.say(f"shark {o.track_id} complete: " + ", ".join(bits)
                 + (("  (" + "; ".join(tags) + ")") if tags else ""), COL_OK)

    def undo(self):
        if self.target_slot:
            self.target_slot = None
            self.say("click target back to automatic")
            return
        if not self.hist:
            carried = [o for o in self.objs if o.kind == "obs" and o.all_preloaded()]
            if carried:
                self.say("nothing of yours to undo here -- the points shown are "
                         "carried from the sparse pass (r to retarget one)")
            else:
                self.say("nothing to undo on this frame")
            return
        rec = self.hist.pop()
        o, slot = rec["obj"], rec["slot"]
        if rec.get("stmt"):
            if o in self.objs:
                self.objs.remove(o)
            self.say(f"removed {o.label()}")
            return
        if rec["old"] is None:
            o.clear(slot)
        else:
            o.set(slot, rec["old"], rec["old_src"])
            self.say(f"{o.name()} {slot} restored to the preloaded point"
                     if rec["old_src"] == "preloaded" else
                     f"{o.name()} {slot} restored")
            return
        if rec["created"] and not o.filled() and o in self.objs:
            self.objs.remove(o)
            self.say(f"removed {o.name()}")
        else:
            self.say(f"{o.name()}: {slot} cleared")

    def mark_not_visible(self):
        tid = self.cur_id["shark"]
        if tid < 0:
            self.say("set a shark id first (i or 0-9)", COL_WARN)
            return
        if self.entry_for("shark", tid) is not None:
            self.say(f"shark {tid} already has an entry on this frame "
                     f"-- press u to clear it", COL_WARN)
            return
        o = Obj("shark", tid, "not_visible")
        self.objs.append(o)
        self.hist.append({"obj": o, "slot": None, "old": None, "old_src": None,
                          "created": True, "stmt": True})
        self.say(f"shark {tid}: recorded NOT VISIBLE on this frame", COL_OK)

    def mark_none_visible(self):
        if self.objs:
            carried = sum(1 for o in self.objs if o.kind == "obs" and o.all_preloaded())
            extra = (f" ({carried} carried from the sparse pass)" if carried else "")
            self.say(f"this frame already has {len(self.objs)} entries{extra} "
                     f"-- press u to clear them first", COL_WARN)
            return
        o = Obj("all", -1, "none_visible")
        self.objs.append(o)
        self.hist.append({"obj": o, "slot": None, "old": None, "old_src": None,
                          "created": True, "stmt": True})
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
        o = Obj(self.cls, tid, "track_end")
        self.objs.append(o)
        self.hist.append({"obj": o, "slot": None, "old": None, "old_src": None,
                          "created": True, "stmt": True})
        self.say(f"{self.cls} {tid} ENDED -- off the active roster", COL_OK)

    def auto_id(self):
        used = set(self.store.ids_used(self.cls))
        used |= {o.track_id for o in self.objs if o.cls == self.cls and o.track_id >= 0}
        if self.cls == "shark":
            used |= self.preload.ids
        i = 0
        while i in used:
            i += 1
        self.cur_id[self.cls] = i
        if self.cls == "board":
            self.board_anon = False
        self.say(f"{self.cls} id -> {i}")

    def retarget(self):
        if self.cls != "shark":
            self.say("retargeting only applies to sharks", COL_WARN)
            return
        order = [None] + list(SLOTS)
        self.target_slot = order[(order.index(self.target_slot) + 1) % len(order)]
        if self.target_slot is None:
            self.say("click target back to automatic (next missing point)")
        else:
            self.say(f"next click sets the {SLOT_NEXT_HINT[self.target_slot]} "
                     f"of shark {self.cur_id['shark']} "
                     f"(overrides whatever is there)", COL_PRE)

    # ---- completeness ----
    def outstanding(self):
        """(track_id, what is missing) for every shark this frame cannot leave.

        An active-roster shark with no entry, or any shark on this frame whose
        three points are not all in, blocks the advance.
        """
        if self.frame_blocked():
            return []
        out = {}
        for tid in self.store.active_roster(self.frame_idx):
            o = self.entry_for("shark", tid)
            if o is None:
                out[tid] = "no entry"
            elif o.kind == "obs" and o.missing():
                out[tid] = "+".join(o.missing())
        for o in self.objs:
            if o.cls == "shark" and o.kind == "obs" and o.missing():
                out.setdefault(o.track_id, "+".join(o.missing()))
        return sorted(out.items())

    def frame_has_user_input(self, fi=None):
        """True if anything on this frame came from the annotator.

        A frame holding only points carried from the sparse pass is a frame that
        was never actually worked, and writing it would blur state (3) -- never
        reached -- into state (1).
        """
        for o in self.store.frames.get(self.frame_idx if fi is None else fi, []):
            if o.kind != "obs" or o.has_clicked():
                return True
        return False

    # ---- navigation ----
    def leave_frame(self):
        fi = self.frame_idx
        self.target_slot = None
        if not self.frame_has_user_input(fi):
            self.store.drop(fi)
            return
        self.store.commit(fi)

    def enter_frame(self):
        self.hist = []
        self.target_slot = None
        if self.cls == "board" and not self.is_board_frame():
            self.cls = "shark"
        self.seed_from_preload()

    def goto_frame(self, target):
        self.leave_frame()
        img = self.scr.goto(target)
        if img is None:
            self.say("could not decode that frame", COL_WARN)
            return
        self.frame_idx = self.scr.idx
        self.v.set_image(img)
        inexact = self.scr.inexact
        self.enter_frame()
        if inexact:
            self.say(f"decoder landed on frame {self.frame_idx}, not {target} "
                     f"-- the CSV records {self.frame_idx}", COL_WARN)

    def advance(self, force=False):
        out = self.outstanding()
        if out and not force:
            self.say("cannot advance: " +
                     ", ".join(f"shark {t} ({w})" for t, w in out) +
                     " -- finish the points, m = not visible, e = ended, "
                     "or shift+N to force", COL_WARN)
            return
        if out and force:
            log_forced_advance(self.name, self.frame_idx, self.timestamp(), out)
            self.forced += 1
            print(f"  forced advance at frame {self.frame_idx}, outstanding: "
                  + ", ".join(f"shark {t} ({w})" for t, w in out))
        prev = self.frame_idx
        nxt = self.frame_idx + self.step
        if self.scr.nframes and nxt > self.scr.nframes - 1:
            self.say("end of video -- press q to quit and save", COL_OK)
            return
        self.goto_frame(nxt)
        if out and force:
            self.say(f"forced past frame {prev} "
                     f"-- logged to audit/annotation_warnings.csv", COL_WARN)

    def back(self):
        if self.frame_idx - self.step < 0:
            self.say("already at the first annotation frame")
            return
        self.goto_frame(self.frame_idx - self.step)

    # ---- rendering ----
    def render(self):
        view = self.v.base_view()
        if self.show_preload:
            self.draw_preload_ghosts(view)
        self.draw_points(view)
        self.v.draw_magnifier(view)
        out = np.vstack([view, np.full((HUD_H, VIEW_W, 3), COL_BG, np.uint8)])
        self.draw_hud(out)
        if self.show_help:
            self.draw_help(out)
        return out

    @staticmethod
    def _onscreen(p, margin=60):
        return -margin <= p[0] <= VIEW_W + margin and -margin <= p[1] <= VIEW_H + margin

    @staticmethod
    def _ip(p):
        return (int(round(max(-9000.0, min(9000.0, p[0])))),
                int(round(max(-9000.0, min(9000.0, p[1])))))

    @staticmethod
    def marker(view, p, col, style, size, thick=1):
        """A marker with a dark halo, so it survives whitecaps and glare."""
        cv2.drawMarker(view, p, COL_HALO, style, size, thick + 2, cv2.LINE_AA)
        cv2.drawMarker(view, p, col, style, size, thick, cv2.LINE_AA)

    @staticmethod
    def label(view, text, org, col, sc=0.5):
        cv2.putText(view, text, org, cv2.FONT_HERSHEY_SIMPLEX, sc, COL_HALO, 3,
                    cv2.LINE_AA)
        cv2.putText(view, text, org, cv2.FONT_HERSHEY_SIMPLEX, sc, col, 1, cv2.LINE_AA)

    @staticmethod
    def dashed(view, a, b, col, thick=1, dash=9, gap=7):
        d = math.dist(a, b)
        if d < 1:
            return
        cv2.line(view, a, b, COL_HALO, thick + 2, cv2.LINE_AA)
        n = int(d // (dash + gap)) + 1
        for i in range(n):
            s = min(1.0, i * (dash + gap) / d)
            e = min(1.0, (i * (dash + gap) + dash) / d)
            p1 = (int(round(a[0] + (b[0] - a[0]) * s)), int(round(a[1] + (b[1] - a[1]) * s)))
            p2 = (int(round(a[0] + (b[0] - a[0]) * e)), int(round(a[1] + (b[1] - a[1]) * e)))
            cv2.line(view, p1, p2, col, thick, cv2.LINE_AA)

    # marker style per slot; preloaded points get a hollow square instead, in a
    # different colour, so the two passes can never be confused on screen
    SLOT_STYLE = {
        "nose": (COL_NOSE, cv2.MARKER_CROSS, 20),
        "dorsal": (COL_DORSAL, cv2.MARKER_TRIANGLE_UP, 16),
        "tail": (COL_TAIL, cv2.MARKER_TILTED_CROSS, 16),
    }

    def draw_preload_ghosts(self, view):
        """The sparse pass exactly as it was recorded, including points that
        have since been overridden -- so a correction stays visible."""
        for p in self.preload.on(self.frame_idx):
            if p.kind != "obs":
                continue
            pts = [self.v.to_screen(*p.pt[s]) for s in ("nose", "tail", "centroid")
                   if p.pt.get(s) is not None]
            if len(pts) == 2:
                a, b = self._ip(pts[0]), self._ip(pts[1])
                if self._onscreen(a) or self._onscreen(b):
                    self.dashed(view, a, b, COL_PRE, 1)
            for q in pts:
                qi = self._ip(q)
                if not self._onscreen(qi):
                    continue
                self.marker(view, qi, COL_PRE, cv2.MARKER_SQUARE, 13)

    def draw_points(self, view):
        for o in self.objs:
            if o.kind != "obs":
                continue
            if o.cls == "shark":
                self.draw_shark(view, o)
            else:
                p = self._ip(self.v.to_screen(*o.pt["centroid"]))
                if not self._onscreen(p):
                    continue
                pre = o.src.get("centroid") == "preloaded"
                col = COL_PRE if pre else (COL_BOARD if o.track_id < 0 else COL_BOARD_ID)
                self.marker(view, p, col,
                            cv2.MARKER_SQUARE if pre else cv2.MARKER_DIAMOND,
                            13 if pre else 18)
                if not pre:
                    cv2.circle(view, p, 2, col, -1, cv2.LINE_AA)
                self.label(view, o.label(), (p[0] + 10, p[1] - 10),
                           COL_EST if o.any_estimated() else col, 0.46)

    def draw_shark(self, view, o):
        scr = {s: self._ip(self.v.to_screen(*o.pt[s]))
               for s in SLOTS if o.pt.get(s) is not None}
        if not any(self._onscreen(p) for p in scr.values()):
            return
        chain = [scr[s] for s in SLOTS if s in scr]
        line_col = COL_EST if o.any_estimated() else COL_SHARK_LINE
        for a, b in zip(chain, chain[1:]):
            cv2.line(view, a, b, COL_HALO, 3, cv2.LINE_AA)
            cv2.line(view, a, b, line_col, 1, cv2.LINE_AA)
        for s, p in scr.items():
            col, style, size = self.SLOT_STYLE[s]
            if o.src.get(s) == "preloaded":
                self.marker(view, p, COL_PRE, cv2.MARKER_SQUARE, 13)
            else:
                self.marker(view, p, col, style, size)
                if s == "nose":
                    cv2.circle(view, p, 3, col, 1, cv2.LINE_AA)
                if s == "dorsal" and o.est_dorsal:
                    cv2.circle(view, p, 9, COL_ESTD, 1, cv2.LINE_AA)
            if o.est.get(s):
                # ring the guessed point itself, so which one is flagged is
                # visible on the frame and not just in the label
                cv2.circle(view, p, 11, COL_EST, 1, cv2.LINE_AA)
        anchor = scr.get("nose") or next(iter(scr.values()))
        self.label(view, o.label(), (anchor[0] + 10, anchor[1] - 10),
                   COL_EST if o.any_estimated() else COL_NOSE)
        if o.track_id == self.cur_id["shark"] and o.missing():
            nxt = self.target_slot or o.next_slot()
            self.label(view, f"click {SLOT_NEXT_HINT[nxt]}",
                       (anchor[0] + 10, anchor[1] + 16), COL_DORSAL, 0.46)

    def draw_hud(self, out):
        F = cv2.FONT_HERSHEY_SIMPLEX
        y = VIEW_H + 18
        LH = 21

        def put(t, x, yy, col=COL_TEXT, sc=0.46):
            cv2.putText(out, t, (x, yy), F, sc, col, 1, cv2.LINE_AA)

        nf = self.scr.nframes
        total = max(1, (max(0, nf - 1) - self.start) // self.step + 1) if nf else 0
        done = (self.frame_idx - self.start) // self.step + 1
        pre_here = len(self.preload.on(self.frame_idx))
        put(self.name, 12, y, (150, 200, 160), 0.48)
        if not self.preload.exists:
            pre_txt, pre_col = "preload: no sparse CSV", COL_DIM
        else:
            pre_txt = (f"preload: {'SHOWN' if self.show_preload else 'hidden'}  "
                       + (f"({pre_here} on this frame)" if pre_here else "(none here)"))
            pre_col = COL_PRE if self.show_preload else COL_DIM
        put(pre_txt, VIEW_W - 430, y, pre_col, 0.46)

        y += LH
        put(f"frame {self.frame_idx} of {max(0, nf - 1)}   "
            f"t={fmt_ts(self.timestamp())} ({self.timestamp():.3f}s @ "
            f"{self.fps:.6f} fps)   progress {done}/{total} (step {self.step})",
            12, y, (140, 190, 235))

        y += LH
        cls_txt = f"class: {self.cls.upper()}"
        if self.cls == "shark":
            cls_txt += f"   id: {self.cur_id['shark']}"
        else:
            cls_txt += ("   id: ANON (-1)" if self.board_anon
                        else f"   id: {self.cur_id['board']}")
        if self.id_mode:
            cls_txt += f"   [id entry: {self.id_buf}_  Enter=ok Esc=cancel]"
        put(cls_txt, 12, y, COL_OK if self.cls == "shark" else COL_BOARD, 0.5)

        y += LH
        put("next point: " + self.next_point_text(), 12, y, COL_DORSAL, 0.5)

        y += LH
        put("ESTIMATED ARMED" if self.estimated_armed else "estimated: off",
            12, y, COL_EST if self.estimated_armed else COL_DIM, 0.48)
        put("ESTIMATED-DORSAL ARMED (fin not visible)" if self.est_dorsal_armed
            else "estimated_dorsal: off",
            240, y, COL_ESTD if self.est_dorsal_armed else COL_DIM, 0.48)
        bf = self.is_board_frame()
        put(f"BOARD FRAME (every {self.board_step})" if bf
            else f"not a board frame (every {self.board_step}) - board keys off",
            640, y, COL_BOARD if bf else COL_DIM, 0.46)

        y += LH
        put(f"this frame: {self.summarize_placed()}", 12, y, COL_TEXT, 0.45)

        y += LH
        stmts = self.preload_statements()
        if stmts and self.show_preload:
            put("sparse pass also noted: "
                + "  |  ".join(s.label() for s in stmts)
                + "   (confirm with m / x / e -- not carried automatically)",
                12, y, COL_PRE, 0.44)
        elif self.preload.ids - self.store.ids_used("shark"):
            missing = sorted(self.preload.ids - self.store.ids_used("shark"))
            put("ids in the sparse pass not yet seen in this pass: "
                + ", ".join(str(i) for i in missing), 12, y, COL_DIM, 0.44)

        y += LH
        out_ids = self.outstanding()
        if out_ids:
            put("OUTSTANDING: " + ", ".join(f"shark {t} ({w})" for t, w in out_ids)
                + "   (finish / m / e, or shift+N to force)", 12, y, COL_WARN, 0.48)
        else:
            roster = self.store.active_roster(self.frame_idx)
            put(f"roster complete ({len(roster)} active shark"
                f"{'' if len(roster) == 1 else 's'}) - n/space to advance",
                12, y, COL_OK, 0.48)

        y += LH
        if self.flash:
            put(self.flash, 12, y, self.flash_col, 0.45)
        else:
            put("h help | s shark  b/B board  i id  a auto-id | d est-dorsal  "
                "? est(point) | m not-visible  x nothing  e end | t preload  "
                "r retarget  u undo | n next  p prev  q quit",
                12, y, (118, 124, 136), 0.41)

    def next_point_text(self):
        if self.cls == "board":
            return ("board centroid (ANON)" if self.board_anon
                    else f"board {self.cur_id['board']} centroid")
        tid = self.cur_id["shark"]
        o = self.entry_for("shark", tid)
        if o is not None and o.kind != "obs":
            return f"shark {tid} is marked {o.kind} -- u to clear"
        if self.target_slot:
            return (f"{SLOT_NEXT_HINT[self.target_slot]} of shark {tid}  "
                    f"[RETARGETED -- will overwrite]")
        nxt = o.next_slot() if o is not None else "nose"
        if nxt is None:
            return f"shark {tid} complete (r retarget, u undo, or pick another id)"
        carried = ""
        if o is not None and o.all_preloaded():
            carried = "  (nose/tail carried from the sparse pass)"
        return f"{SLOT_NEXT_HINT[nxt]} of shark {tid}{carried}"

    def summarize_placed(self):
        if not self.objs:
            return "nothing placed"
        return "  |  ".join(o.label() for o in self.objs)

    def draw_help(self, out):
        F = cv2.FONT_HERSHEY_SIMPLEX
        pad = 30
        w = min(VIEW_W - 2 * pad, 940)
        h = min(VIEW_H - 2 * pad, 46 + 23 * len(HELP_LINES))
        x0 = (VIEW_W - w) // 2
        y0 = max(10, (VIEW_H - h) // 2)
        panel = out[y0:y0 + h, x0:x0 + w]
        out[y0:y0 + h, x0:x0 + w] = cv2.addWeighted(
            panel, 0.15, np.full_like(panel, (20, 22, 27)), 0.85, 0)
        cv2.rectangle(out, (x0, y0), (x0 + w - 1, y0 + h - 1), (95, 100, 115), 1)
        y = y0 + 28
        cv2.putText(out, "controls  (h to close)", (x0 + 18, y), F, 0.54,
                    (150, 200, 160), 1, cv2.LINE_AA)
        y += 22
        for key, desc in HELP_LINES:
            if y > y0 + h - 8:
                break
            cv2.putText(out, key, (x0 + 18, y), F, 0.44, (120, 205, 245), 1, cv2.LINE_AA)
            cv2.putText(out, desc, (x0 + 150, y), F, 0.44, COL_TEXT, 1, cv2.LINE_AA)
            y += 23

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
        elif kk == ord('d'):
            self.est_dorsal_armed = not self.est_dorsal_armed
            self.say("ESTIMATED-DORSAL armed: this shark's DORSAL POINT ONLY is "
                     "a guess (fin not visible)" if self.est_dorsal_armed
                     else "estimated_dorsal cleared", COL_ESTD)
        elif kk in (ord('?'), ord('/')):
            self.estimated_armed = not self.estimated_armed
            self.say("ESTIMATED armed for the NEXT POINT ONLY (that point is "
                     "obscured; the others are unaffected)"
                     if self.estimated_armed else "estimated flag cleared", COL_EST)
        elif kk == ord('m'):
            self.mark_not_visible()
        elif kk == ord('x'):
            self.mark_none_visible()
        elif kk == ord('e'):
            self.end_track()
        elif kk == ord('t'):
            self.show_preload = not self.show_preload
            self.say(f"preloaded sparse annotations "
                     f"{'shown' if self.show_preload else 'hidden'} "
                     f"(display only -- carried points are unaffected)", COL_PRE)
        elif kk == ord('r'):
            self.retarget()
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
        return self.forced, self.overrides


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Three-point shark annotation: nose, dorsal fin tip, tail tip.")
    ap.add_argument("video", help="video path, or a filename under data/originals/")
    ap.add_argument("--step", type=int, default=3,
                    help="SHARK annotation interval in frames (default 3)")
    ap.add_argument("--board-step", type=int, default=30,
                    help="BOARD annotation interval in frames (default 30)")
    ap.add_argument("--start", type=int, default=None,
                    help="start frame (default: resume after the last annotated frame)")
    ap.add_argument("--force", action="store_true",
                    help="annotate even if the video is listed in audit/derived_videos.txt")
    ap.add_argument("--fps", type=float, default=None,
                    help="override the detected frame rate (rarely needed)")
    ap.add_argument("--no-preload", action="store_true",
                    help="ignore annotations/<video>_points.csv entirely")
    ap.add_argument("--viewport", help="window size WxH (default: fitted to the screen)")
    ap.add_argument("--mag-panel", type=int, default=220,
                    help="magnifier inset size in screen px (default 220)")
    ap.add_argument("--mag-zoom", type=float, default=4.0,
                    help="magnifier magnification, 4-8 is the useful range (default 4)")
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
    sparse_path = os.path.join(ANNOTATIONS, f"{stem}_points.csv")
    csv_path = os.path.join(ANNOTATIONS, f"{stem}_points_dense.csv")
    if os.path.abspath(csv_path) == os.path.abspath(sparse_path):
        scr.release()
        die("refusing to run: the dense output would overwrite the sparse pass", 5)

    preload = Preload(None if a.no_preload else sparse_path)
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
            scr.release()
            die("--viewport wants WxH, e.g. 1600x900")
    else:
        fit_viewport()

    print(f"video      {os.path.relpath(path, ROOT)}")
    print(f"frame      {scr.w}x{scr.h}, {scr.nframes} frames")
    print(f"fps        {fps:.9f}  ({fps_src})")
    print(f"steps      sharks every {a.step} frames "
          f"({fps / a.step:.2f} obs/s), boards every {a.board_step}")
    if preload.exists:
        ov = preload.overlap_frames(a.step, start)
        print(f"preload    {os.path.relpath(sparse_path, ROOT)}: "
              f"{preload.n_rows} rows on {len(preload.frames)} frames; "
              f"{len(ov)} of them land on this pass's sampling")
        if preload.ids:
            print(f"           shark ids in the sparse pass: "
                  f"{', '.join(str(i) for i in sorted(preload.ids))}")
    elif not a.no_preload:
        print(f"preload    none at {os.path.relpath(sparse_path, ROOT)}")
    rows0, dors0 = store.counts()
    print(f"csv        {os.path.relpath(csv_path, ROOT)}"
          + (f"  ({rows0} rows, {dors0} dorsal points loaded)" if store.frames
             else "  (new)"))
    if resumed:
        print(f"resuming   last annotated frame {store.last_frame()}, "
              f"starting at {start}")
    roster = store.active_roster(start)
    if roster:
        print(f"roster     active shark ids carried in: "
              f"{', '.join(str(i) for i in roster)}")
    print(f"viewport   {VIEW_W}x{VIEW_H} (+{HUD_H} HUD)")
    print("\nclick order is NOSE -> DORSAL FIN TIP -> TAIL TIP, enforced.")
    print("press h in the window for the full key list\n")

    win = f"annotate3 - {name}"
    try:
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    except cv2.error as e:
        scr.release()
        die(f"no GUI available ({e})", 4)

    try:
        ann = Annotator(path, store, preload, scr, fps, a.step, a.board_step,
                        start, fps_src)
    except RuntimeError as e:
        scr.release()
        die(str(e), 3)
    ann.v.mag_panel = max(120, a.mag_panel)
    ann.v.mag_zoom = max(1.0, a.mag_zoom)

    forced = overrides = 0
    try:
        forced, overrides = ann.run(win)
    except KeyboardInterrupt:
        ann.leave_frame()
    finally:
        scr.release()
        cv2.destroyAllWindows()
        for _ in range(4):
            cv2.waitKey(1)

    rows, dors = store.counts()
    print(f"\nsaved {rows} rows across {len(store.frames)} frames "
          f"({dors} dorsal points) -> {os.path.relpath(csv_path, ROOT)}")
    if forced:
        print(f"{forced} forced advance(s) logged to "
              f"{os.path.relpath(WARNINGS, ROOT)}")
    if overrides:
        print(f"{overrides} preloaded point(s) overridden, logged to "
              f"{os.path.relpath(OVERRIDES, ROOT)}")


if __name__ == "__main__":
    main()
