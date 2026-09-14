#!/usr/bin/env python3
"""
measure.py - click the nose and tail of a shark; the pixel length goes straight
into audit/clip_scores.csv.

Scrub through the video in the window with the arrow keys, click two points,
press 's'. No frame numbers to look up or type.

Usage
-----
  python3 tools/measure.py --all                  # walk every clip, save advances
  python3 tools/measure.py --all --skip-done      # only clips not yet filled in
  python3 tools/measure.py --all --only 2021091   # filter by filename substring
  python3 tools/measure.py VIDEO                  # one clip, scrub from the start
  python3 tools/measure.py VIDEO --frame 908      # one clip, open at a frame
  python3 tools/measure.py --image FRAME.png --video VIDEO   # a saved still

Keys
----
  left click     place nose, then tail (a third click starts over)
  z / r          undo last point / reset both
  left,right     step 1 frame          up,down      step 10 frames
  [ / ]          step 1 second         g            goto frame (digits, Enter)
  + / - / 1 / f  zoom in, out, 100%, fit to window
  right-drag     pan                   d            toggle left-drag panning
  s              save and go to next clip
  n              next clip without saving
  q / Esc        quit
"""
import argparse, csv, math, os, re, subprocess, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import grab_frame as gf

import cv2
import numpy as np

ROOT = gf.ROOT
AUDIT = os.path.join(ROOT, "audit")
SCORES = os.path.join(AUDIT, "clip_scores.csv")
MEASUREMENTS = os.path.join(AUDIT, "measurements.csv")
METADATA = os.path.join(AUDIT, "metadata.csv")

VIEW_W, VIEW_H = 1400, 830
HUD_H = 118


def fit_viewport():
    """Size the window to the screen's usable area.

    If the window is taller than the desktop, macOS scales the whole thing down
    to fit and OpenCV then maps clicks back up by that factor -- so '100% zoom'
    is not 1:1 and each screen pixel covers more than one image pixel. Fitting
    the viewport up front keeps 100% honest and clicks pixel-exact.
    """
    global VIEW_W, VIEW_H
    sw, sh = 1680, 1000
    try:
        import AppKit
        f = AppKit.NSScreen.mainScreen().visibleFrame()   # excludes menu bar + dock
        sw, sh = int(f.size.width), int(f.size.height)
    except Exception:
        pass
    # Measured on this machine: a 1003 px tall window gets scaled to 0.82, a
    # 900 px one is 1:1. Stay well under the ceiling rather than at it.
    total_h = min(int(sh * 0.85), 1400)
    VIEW_W = max(640, min(int(sw * 0.85), 1800))
    VIEW_H = max(400, total_h - HUD_H)
    return VIEW_W, VIEW_H

# arrow keycodes differ by backend: Cocoa vs GTK/Qt
K_LEFT = (63234, 81, 2424832)
K_RIGHT = (63235, 83, 2555904)
K_UP = (63232, 82, 2490368)
K_DOWN = (63233, 84, 2621440)
K_ENTER = (13, 10)


class Scrubber:
    """Native-resolution frame access. cv2 decodes at full size -- no scaling."""

    def __init__(self, path):
        self.path = path
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise RuntimeError(f"could not open video: {path}")
        self.nframes = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 0
        self.w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.idx = -1
        self.frame = None

    def goto(self, n):
        n = max(0, min(n, max(0, self.nframes - 1)))
        if n == self.idx:
            return self.frame
        if n == self.idx + 1:                      # sequential: exact and cheap
            ok, f = self.cap.read()
        else:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, n)
            ok, f = self.cap.read()
        if not ok or f is None:
            return self.frame
        # trust the decoder's own position over the requested one
        pos = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        self.idx = pos if pos >= 0 else n
        self.frame = f
        return self.frame

    def release(self):
        try:
            self.cap.release()
        except Exception:
            pass


class Viewer:
    def __init__(self, img, meta):
        self.set_image(img)
        self.meta = meta
        self.pts = []
        self.cursor = (0, 0)
        self.drag_pan = False
        self._panning = False
        self._pan_anchor = None
        self.numbuf = ""
        self.events = 0
        self.clicks = 0
        self._down_seen = False
        self.goto_mode = False
        self.flash = ""
        self.fit()

    def set_image(self, img):
        self.img = img
        self.ih, self.iw = img.shape[:2]

    # ---- view transform -------------------------------------------------
    def fit(self):
        self.scale = min(VIEW_W / self.iw, VIEW_H / self.ih)
        self.ox = self.iw / 2 - VIEW_W / (2 * self.scale)
        self.oy = self.ih / 2 - VIEW_H / (2 * self.scale)

    def zoom(self, factor, anchor=None):
        ax, ay = anchor or (VIEW_W / 2, VIEW_H / 2)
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

    # ---- rendering ------------------------------------------------------
    def render(self):
        M = np.array([[self.scale, 0, -self.ox * self.scale],
                      [0, self.scale, -self.oy * self.scale]], dtype=np.float32)
        interp = cv2.INTER_NEAREST if self.scale >= 2.0 else cv2.INTER_LINEAR
        view = cv2.warpAffine(self.img, M, (VIEW_W, VIEW_H), flags=interp,
                              borderMode=cv2.BORDER_CONSTANT,
                              borderValue=(18, 20, 24))

        for i, (ix, iy) in enumerate(self.pts):
            sx, sy = self.to_screen(ix, iy)
            col = (90, 220, 90) if i == 0 else (90, 160, 255)
            p = (int(round(sx)), int(round(sy)))
            cv2.drawMarker(view, p, col, cv2.MARKER_CROSS, 22, 1, cv2.LINE_AA)
            cv2.circle(view, p, 3, col, 1, cv2.LINE_AA)
            cv2.putText(view, "nose" if i == 0 else "tail", (p[0] + 9, p[1] - 9),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)

        if len(self.pts) == 2:
            a = np.round(self.to_screen(*self.pts[0])).astype(int)
            b = np.round(self.to_screen(*self.pts[1])).astype(int)
            cv2.line(view, tuple(a), tuple(b), (60, 230, 250), 1, cv2.LINE_AA)

        return self.draw_hud(view)

    def draw_hud(self, view):
        out = np.vstack([view, np.full((HUD_H, VIEW_W, 3), (26, 28, 33), np.uint8)])
        F = cv2.FONT_HERSHEY_SIMPLEX
        y = VIEW_H + 21
        m = self.meta

        def put(t, x, yy, col=(225, 228, 235), sc=0.48):
            cv2.putText(out, t, (x, yy), F, sc, col, 1, cv2.LINE_AA)

        head = f"[{m.get('pos','')}] {m['name']}"
        put(head, 12, y, (150, 200, 160))

        nf = m.get("nframes") or 0
        fr = m.get("frame")
        bar = f"frame {fr}/{max(0,nf-1)}   t={m.get('t','?')}"
        if m.get("alt") is not None:
            bar += f"   alt {m['alt']} m"
        if m.get("gsd_cm"):
            bar += f"   GSD {m['gsd_cm']:.3f} cm/px"
        put(bar, 12, y + 24, (140, 190, 235))

        lp = self.length_px()
        if lp is None:
            put("click the NOSE, then the TAIL" if not self.pts else "now click the TAIL",
                12, y + 48, (235, 190, 90))
        else:
            g = m.get("gsd_cm")
            t = f"length: {lp:.1f} px"
            t += (f"   =  {lp * g / 100:.2f} m" if g else "   (no telemetry - px only)")
            t += "      press 's' to save"
            put(t, 12, y + 48, (120, 240, 190), 0.56)

        cx, cy = self.cursor
        tail = (f"zoom {self.scale*100:.0f}%   cursor ({cx:.0f},{cy:.0f})"
                f"   clicks {self.clicks}/evt {self.events}")
        if self.drag_pan:
            tail += "   [drag-pan ON]"
        if self.goto_mode:
            tail += f"   goto frame: {self.numbuf}_  (Enter to jump, Esc to cancel)"
        if self.flash:
            tail += f"   {self.flash}"
        put(tail, 12, y + 70, (140, 146, 158))
        put("click nose/tail | z undo  r reset | arrows step 1/10  [ ] 1s  g goto | "
            "+ - 1 f zoom | s save+next  n next  q quit", 12, y + 92, (118, 124, 136), 0.42)
        return out

    def length_px(self):
        if len(self.pts) != 2:
            return None
        (x1, y1), (x2, y2) = self.pts
        return math.hypot(x2 - x1, y2 - y1)


def place_point(v, x, y):
    if len(v.pts) >= 2:
        v.pts = []
    v.pts.append(v.to_image(x, y))
    v.clicks += 1


def on_mouse(event, x, y, flags, v):
    v.events += 1
    if event == cv2.EVENT_MOUSEMOVE:
        v.cursor = v.to_image(x, y)
        if v._panning and v._pan_anchor:
            px, py = v._pan_anchor
            v.pan(px - x, py - y)
            v._pan_anchor = (x, y)
    elif event == cv2.EVENT_LBUTTONDOWN:
        v._down_seen = True
        if v.drag_pan:
            v._panning, v._pan_anchor = True, (x, y)
        else:
            place_point(v, x, y)
    elif event == cv2.EVENT_LBUTTONUP:
        if not v._down_seen and not v.drag_pan:
            place_point(v, x, y)      # backend only reports button-up
        v._panning, v._pan_anchor = False, None
    elif event == cv2.EVENT_RBUTTONUP:
        v._panning, v._pan_anchor = False, None
    elif event == cv2.EVENT_RBUTTONDOWN:
        v._panning, v._pan_anchor = True, (x, y)


# ---------------------------------------------------------------------------
def telemetry_for(video, frame_idx, width):
    """(gsd_cm_per_px, altitude_m) at this frame, or (None, None)."""
    if not video:
        return None, None
    tel = gf.telemetry_at(video, max(0, frame_idx))
    if not tel:
        return None, None
    try:
        alt = float(tel.get("altitude"))
        fl = float(tel.get("focal_len")) / 10.0
        return gf.REF_WIDTH_35MM * alt / (fl * width) * 100.0, alt
    except Exception:
        return None, None


def save(video, frame, t, pts, length_px, gsd_cm, alt):
    base = os.path.basename(video) if video else ""
    length_m = length_px * gsd_cm / 100 if gsd_cm else ""

    new = not os.path.exists(MEASUREMENTS)
    with open(MEASUREMENTS, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["filename", "frame", "timestamp", "x1", "y1", "x2", "y2",
                        "length_px", "gsd_cm_per_px", "altitude_m", "length_m"])
        w.writerow([base, frame, t,
                    round(pts[0][0], 1), round(pts[0][1], 1),
                    round(pts[1][0], 1), round(pts[1][1], 1),
                    round(length_px, 1), round(gsd_cm, 3) if gsd_cm else "",
                    round(alt, 2) if alt else "",
                    round(length_m, 3) if length_m != "" else ""])

    if not os.path.exists(SCORES) or not base:
        return f"{length_px:.1f} px -> measurements.csv"
    rows = list(csv.DictReader(open(SCORES)))
    if not rows:
        return "clip_scores.csv is empty"
    cols = list(rows[0].keys())
    for r in rows:
        if r["filename"] == base:
            old = r.get("shark_len_px", "")
            r["shark_len_px"] = round(length_px, 1)
            with open(SCORES, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=cols)
                w.writeheader()
                w.writerows(rows)
            note = f" (was {old})" if old else ""
            return f"saved {round(length_px,1)} px{note}"
    return f"{base} not in clip_scores.csv"


def build_worklist(args):
    """Clip filenames in clip_scores.csv order, with their resolved paths."""
    if not os.path.exists(SCORES):
        sys.exit(f"missing {SCORES} -- run tools/audit_inventory.py first")
    rows = list(csv.DictReader(open(SCORES)))
    groups = {}
    if os.path.exists(METADATA):
        groups = {r["filename"]: r.get("group", "") for r in csv.DictReader(open(METADATA))}
    work = []
    for r in rows:
        fn = r["filename"]
        if args.only and args.only.lower() not in fn.lower():
            continue
        if args.skip_done and r.get("shark_len_px"):
            continue
        if args.skip_tracking and groups.get(fn) == "tracking_output":
            continue
        work.append(fn)
    return work


def run_clip(win, video, start_frame, pos_label, image=None):
    """Interactive loop for one clip. Returns 'saved' | 'next' | 'quit'."""
    scr = None
    if image is not None:
        img, nframes, fps = image, 0, 0
        frame_idx = start_frame or 0
    else:
        scr = Scrubber(video)
        frame_idx = max(0, min(start_frame or 0, max(0, scr.nframes - 1)))
        img = scr.goto(frame_idx)
        if img is None:
            raise RuntimeError("could not read any frame")
        frame_idx = scr.idx
        nframes, fps = scr.nframes, scr.fps

    gsd, alt = telemetry_for(video, frame_idx, img.shape[1])
    meta = {"name": os.path.basename(video) if video else "image",
            "pos": pos_label, "frame": frame_idx, "nframes": nframes,
            "t": gf.fmt_ts(frame_idx / fps) if fps else "?",
            "gsd_cm": gsd, "alt": round(alt, 1) if alt else None}
    v = Viewer(img, meta)
    # The Cocoa backend does not realize the window's content view until the
    # first imshow, and setMouseCallback binds to that view -- attaching before
    # the first frame is shown leaves the callback silently unbound (keys still
    # work, clicks never arrive). Show a frame, pump the queue, then attach.
    cv2.imshow(win, v.render())
    cv2.waitKey(1)
    cv2.setMouseCallback(win, on_mouse, v)

    def step(delta):
        nonlocal frame_idx
        if scr is None:
            return
        f = scr.goto(frame_idx + delta)
        if f is None:
            return
        frame_idx = scr.idx
        v.set_image(f)
        v.pts = []
        g, a = telemetry_for(video, frame_idx, f.shape[1])
        v.meta.update({"frame": frame_idx, "gsd_cm": g,
                       "alt": round(a, 1) if a else None,
                       "t": gf.fmt_ts(frame_idx / fps) if fps else "?"})

    result = "next"
    try:
        while True:
            cv2.imshow(win, v.render())
            k = cv2.waitKeyEx(16)
            if k == -1:
                if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    result = "quit"
                    break
                continue
            kk = k & 0xFF
            v.flash = ""

            if k in K_LEFT:
                step(-1)
            elif k in K_RIGHT:
                step(1)
            elif k in K_UP:
                step(10)
            elif k in K_DOWN:
                step(-10)
            elif kk == ord('['):
                step(-int(round(fps or 30)))
            elif kk == ord(']'):
                step(int(round(fps or 30)))
            elif kk == ord('g'):
                v.goto_mode = True
                v.numbuf = ""
            elif v.goto_mode and 48 <= kk <= 57:
                v.numbuf += chr(kk)
            elif v.goto_mode and kk in (8, 127):
                v.numbuf = v.numbuf[:-1]
            elif v.goto_mode and (k in K_ENTER or kk in K_ENTER):
                if v.numbuf:
                    step(int(v.numbuf) - frame_idx)
                v.numbuf, v.goto_mode = "", False
            elif v.goto_mode and kk == 27:
                v.numbuf, v.goto_mode = "", False
            elif kk in (ord('+'), ord('=')):
                v.zoom(1.25)
            elif kk in (ord('-'), ord('_')):
                v.zoom(1 / 1.25)
            elif kk == ord('1'):
                v.zoom_to(1.0)
            elif kk == ord('f'):
                v.fit()
            elif kk == ord('d'):
                v.drag_pan = not v.drag_pan
            elif kk == ord('z'):
                if v.pts:
                    v.pts.pop()
            elif kk == ord('r'):
                v.pts = []
            elif kk == ord('n'):
                result = "next"
                break
            elif kk in (ord('q'), 27):
                result = "quit"
                break
            elif kk == ord('s'):
                lp = v.length_px()
                if lp is None:
                    v.flash = "place both points first"
                else:
                    msg = save(video, frame_idx, v.meta["t"], v.pts, lp,
                               v.meta.get("gsd_cm"), alt if alt else
                               (v.meta.get("alt") or 0))
                    print(f"  {os.path.basename(video)}: {msg}")
                    result = "saved"
                    break
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                result = "quit"
                break
    finally:
        if scr:
            scr.release()
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", nargs="?")
    ap.add_argument("--all", action="store_true", help="walk every clip in clip_scores.csv")
    ap.add_argument("--skip-done", action="store_true", help="skip clips already filled in")
    ap.add_argument("--skip-tracking", action="store_true",
                    help="skip the Tracking/ render clips")
    ap.add_argument("--only", help="filename substring filter")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--frame", "-f", type=int)
    g.add_argument("--time", "-t")
    ap.add_argument("--image", help="measure an existing still instead of a video")
    ap.add_argument("--viewport", help="window size WxH, e.g. 1600x900 "
                                       "(default: fitted to the screen)")
    a = ap.parse_args()

    if not a.all and not a.video and not a.image:
        sys.exit("give a VIDEO, or --all to walk every clip")

    if a.viewport:
        try:
            global VIEW_W, VIEW_H
            w_, h_ = a.viewport.lower().split("x")
            VIEW_W, VIEW_H = int(w_), int(h_)
        except Exception:
            sys.exit("--viewport wants WxH, e.g. 1600x900")
    else:
        fit_viewport()
    print(f"viewport {VIEW_W}x{VIEW_H} (+{HUD_H} HUD)")
    win = "measure - click nose then tail"
    try:
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    except cv2.error as e:
        sys.exit(f"no GUI available ({e})")

    # ---- single still ----
    if a.image:
        img = cv2.imread(a.image, cv2.IMREAD_COLOR)
        if img is None:
            sys.exit(f"could not read image: {a.image}")
        video = gf.resolve_video(a.video) if a.video else None
        fi = a.frame
        if fi is None:
            m = re.search(r"_f(\d{4,})_", os.path.basename(a.image))
            fi = int(m.group(1)) if m else 0
        run_clip(win, video, fi, "still", image=img)
        cv2.destroyAllWindows()
        for _ in range(4):
            cv2.waitKey(1)
        return

    # ---- work list ----
    if a.all:
        names = build_worklist(a)
        if not names:
            sys.exit("nothing to do (try without --skip-done)")
    else:
        names = [a.video]

    print(f"{len(names)} clip(s).  s = save+next, n = skip, q = quit\n")
    saved = skipped = 0
    for i, name in enumerate(names, 1):
        try:
            video = gf.resolve_video(name)
        except SystemExit:
            print(f"[{i}/{len(names)}] {name}: not found, skipping")
            continue
        start = a.frame
        if start is None and a.time:
            vm = gf.probe(video)
            start = int(round(gf.parse_time(a.time) * (vm["fps"] or 30)))
        print(f"[{i}/{len(names)}] {os.path.basename(video)}")
        try:
            r = run_clip(win, video, start or 0, f"{i}/{len(names)}")
        except Exception as e:
            print(f"  !! {e}")
            continue
        if r == "quit":
            print("\nstopped.")
            break
        saved += (r == "saved")
        skipped += (r == "next")

    cv2.destroyAllWindows()
    for _ in range(4):
        cv2.waitKey(1)
    print(f"\n{saved} saved, {skipped} skipped -> "
          f"{os.path.relpath(SCORES, ROOT)} + {os.path.relpath(MEASUREMENTS, ROOT)}")


if __name__ == "__main__":
    main()
