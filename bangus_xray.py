"""Bangus X-Ray Mirror: live camera -> find the fish -> draw an X-ray on it.

    python bangus_xray.py              webcam 0
    python bangus_xray.py --camera 1   another camera
    python bangus_xray.py --video f.mp4
    python bangus_xray.py --demo       fake fish, no camera needed
    python bangus_xray.py --px-per-cm 12   show real sizes (see README)
    python bangus_xray.py --model runs/segment/bangus/weights/best.pt   use the trained bangus detector

The anatomy is an illustration, not a real scan of the fish.
Needs bangus_detect.py next to this file when --model is used.
"""
import argparse, functools, os, time
import cv2
import numpy as np

from bangus_detect import AsyncYolo, orient_pose   # CHANGED: threaded detector + head/tail logic

N = 32  # how many slices we cut the fish into


# ---------- input -------------------------------------------------------

def open_source(args):
    if args.demo:
        return None
    if args.video:
        cap = cv2.VideoCapture(args.video)
    else:
        # DirectShow can refuse to open by index on some Windows setups, so try several backends
        apis = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
        cap = None
        for api in apis:
            cap = cv2.VideoCapture(args.camera, api)
            if cap.isOpened() and cap.read()[0]:
                break
            cap.release()
            cap = None
        if cap is None:
            raise SystemExit(f"Can't open camera {args.camera} with any backend. "
                             "Run: python bangus_xray.py --list-cameras")
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # less lag
        return cap
    if not cap.isOpened():
        raise SystemExit("Can't open the video file")
    return cap


def demo_frame(t, W, H):
    """A fake fish that swims around, so you can test without a camera."""
    s = W / 960
    prof = [(0, 3), (.05, 38), (.15, 70), (.3, 90), (.45, 92),
            (.6, 72), (.75, 38), (.83, 24), (.87, 30), (1, 112)]
    wave = lambda u: np.sin(t * 2.2 - u * 4) * 22 * u * u
    top = [(-380 + 760 * u, wave(u) - h) for u, h in prof]
    mid = [(-380 + 760 * .9, wave(.9))]
    bottom = [(-380 + 760 * u, wave(u) + h * .95) for u, h in prof[::-1]]
    p = np.array(top + mid + bottom)
    a = np.sin(t * .5) * .12
    rot = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    p = p @ rot + (W / 2 / s, H / 2 / s + np.sin(t * .7) * 25)

    fish = np.zeros((H, W), np.uint8)
    cv2.fillPoly(fish, [(p * s).astype(np.int32)], 255, cv2.LINE_AA)
    img = np.full((H, W, 3), (18, 16, 11), np.uint8)
    g = np.interp(np.linspace(0, 1, H), [0, .45, 1], [.33, .77, .94])
    # dark back, light belly
    skin = np.stack([83 + 150 * g, 112 + 125 * g, 105 + 130 * g], 1)
    skin = np.broadcast_to(skin[:, None, :], (H, W, 3)).astype(np.uint8)
    img[fish > 0] = skin[fish > 0]
    return img


# ---------- finding the fish -------------------------------------------

class YoloDetector:
    """Plain (blocking) YOLO finder. No longer used by main(): AsyncYolo from
    bangus_detect.py replaces it. Kept here as a simple reference/fallback.

    Returns the outline of the best fish as a polygon (pixels of the frame it
    was given) and the model's confidence. Needs: pip install ultralytics
    Train your own weights with train_detector.py.
    """
    def __init__(self, weights, conf=.4, imgsz=640, classes=None, device=None):
        try:
            from ultralytics import YOLO
        except ImportError:
            raise SystemExit("--model needs ultralytics:  pip install ultralytics")
        if not os.path.exists(weights):
            raise SystemExit(f"Model file not found: {weights}")
        self.model = YOLO(weights)
        if self.model.task != "segment":
            raise SystemExit("The model must be a segmentation model (yolo11n-seg.pt ...)")
        self.conf, self.imgsz, self.device = conf, imgsz, device
        self.classes = classes   # None = any class; the model should only know bangus
        self.last_ms = 0.0

    def __call__(self, frame):
        t = time.perf_counter()
        r = self.model.predict(frame, conf=self.conf, imgsz=self.imgsz, classes=self.classes,
                               device=self.device, verbose=False)[0]
        self.last_ms = (time.perf_counter() - t) * 1000
        if r.masks is None or len(r.masks.xy) == 0:
            return None, 0.0
        scores = r.boxes.conf.cpu().numpy()
        i = int(scores.argmax())                  # one fish: keep the most confident
        poly = r.masks.xy[i]
        if len(poly) < 3:
            return None, 0.0
        return poly.astype(np.float32), float(scores[i])


class Tracker:
    def __init__(self, detector=None):
        self.detector = detector  # None = old colour method (baseline B0)
        self.calib = None    # picture of the empty table (optional)
        self.pose = None     # last result: N+2 rows of (x, y, half width)
        self.shade = 0.0     # brightness difference between the two sides of the fish
        self.belly_up = False
        self.belly_model = None   # optional BellySide classifier (--belly)
        self.belly_p = .5         # smoothed chance that the belly is up (head-first view)
        self._n = 0
        self.quality = 0.0   # 0..1: detector confidence (yolo) or outline solidity (colour)

    def find(self, frame, thr):
        """Returns (pose, mask), or (None, None) if no fish was found."""
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (320, 320 * h // w), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (3, 3), 0)
        sh, sw = small.shape[:2]

        if self.detector is not None:
            # learned detector: it already says what is bangus and what is not
            poly, conf = self.detector(frame)
            if poly is None:
                self.pose = None          # lost the fish: do not smooth towards old position
                return None, None
            on = np.zeros((sh, sw), np.uint8)
            cv2.fillPoly(on, [np.round(poly * (sw / w)).astype(np.int32)], 1)
            # empty-scene check (press B): a real fish must differ from the empty picture
            if self.calib is not None and self.calib.shape == small.shape and on.any():
                diff = small.astype(np.float32) - self.calib
                diff -= np.median(diff.reshape(-1, 3), 0)      # ignore auto-exposure shifts
                changed = np.linalg.norm(diff, axis=2) > max(15, thr * .5)
                if changed[on > 0].mean() < .5:
                    self.pose = None
                    return None, None
        else:
            # background colour = median colour of the image border
            if self.calib is not None and self.calib.shape == small.shape:
                bg = self.calib
            else:
                edges = [small[:3], small[-3:], small[:, :3], small[:, -3:]]
                bg = np.median(np.concatenate([e.reshape(-1, 3) for e in edges]), 0)

            # pixels far from the background colour = fish
            diff = np.linalg.norm(small.astype(np.float32) - bg, axis=2)
            on = (diff > thr).astype(np.uint8)
            on = cv2.morphologyEx(on, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            on = cv2.morphologyEx(on, cv2.MORPH_CLOSE, kernel)

        # keep only the biggest blob
        found, _ = cv2.findContours(on, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not found:
            return None, None
        blob = max(found, key=cv2.contourArea)
        area = cv2.contourArea(blob)
        if area < 0.02 * sw * sh or area > 0.7 * sw * sh:
            return None, None
        if self.detector is not None:
            self.quality = conf
        else:  # smooth, compact outline = good tracking (fish is a simple shape)
            self.quality = float(area / max(cv2.contourArea(cv2.convexHull(blob)), 1))
        fill = np.zeros((sh, sw), np.uint8)
        cv2.drawContours(fill, [blob], -1, 255, -1)

        # body direction = main axis of the blob (PCA)
        ys, xs = np.nonzero(fill)
        cx, cy = xs.mean(), ys.mean()
        dx, dy = xs - cx, ys - cy
        ang = .5 * np.arctan2(2 * (dx * dy).sum(), (dx * dx).sum() - (dy * dy).sum())
        co, si = np.cos(ang), np.sin(ang)
        u = dx * co + dy * si    # along the fish
        v = -dx * si + dy * co   # across the fish
        lo, hi = u.min(), u.max()

        # cut into N slices; centre + half width of each slice
        k = np.minimum(N - 1, ((u - lo) / (hi - lo) * N).astype(int))
        vmin = np.full(N, 1e9)
        vmax = np.full(N, -1e9)
        np.minimum.at(vmin, k, v)
        np.maximum.at(vmax, k, v)
        for i in range(1, N):  # empty slice? copy the one before
            if vmin[i] > vmax[i]:
                vmin[i], vmax[i] = vmin[i - 1], vmax[i - 1]
        w5 = np.array([1, 2, 3, 2, 1]) / 9
        smooth = lambda x: np.convolve(np.pad(x, 2, mode="edge"), w5, "valid")
        centre, half = smooth((vmin + vmax) / 2), smooth((vmax - vmin) / 2)

        # back to image pixels. Add snout and tail tip as the two end points.
        uu = np.concatenate([[lo], lo + (np.arange(N) + .5) / N * (hi - lo), [hi]])
        cc = np.concatenate([centre[:1], centre, centre[-1:]])
        hh = np.concatenate([half[:1], half, half[-1:]])
        sc = w / sw
        pose = np.stack([(cx + uu * co - cc * si) * sc,
                         (cy + uu * si + cc * co) * sc, hh * sc], 1)

        # CHANGED: head = the thick end of the body (was: "head on the left")
        pose = orient_pose(pose, self.pose)
        # did the head and tail change places? then start fresh, don't blend
        turned = (self.pose is not None and
                  np.dot(pose[-1, :2] - pose[0, :2], self.pose[-1, :2] - self.pose[0, :2]) < 0)
        if turned:
            self.pose = None
        self.find_belly(small, pose, w / sw)
        if self.belly_model is not None:          # learned belly side beats the brightness guess
            self._n += 1
            if self.pose is None or self._n % 3 == 0:     # every 3rd frame is enough
                p = self.belly_model(frame, pose)
                self.belly_p = p if self.pose is None else .7 * self.belly_p + .3 * p
            if self.belly_p > .6:
                self.belly_up = True
            elif self.belly_p < .4:
                self.belly_up = False
        if self.pose is not None:
            dist = np.hypot(*(pose[0, :2] - self.pose[0, :2])) / (w / 960)
            if dist < 200:            # smooth small jitter, follow fast moves
                pose = self.pose + (pose - self.pose) * min(1, .35 + dist / 30)
        self.pose = pose

        mask = cv2.resize(fill, (w, h), interpolation=cv2.INTER_LINEAR)
        return pose, cv2.GaussianBlur(mask, (0, 0), 1.5 * sc)

    def find_belly(self, small, pose, sc):
        """A bangus has a dark back and a silver belly: the brighter side is the belly."""
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        u, v = np.meshgrid(np.linspace(.2, .7, 30), np.linspace(.25, .75, 6))

        def brightness(sign):
            xy = np.round(warp(pose, np.stack([u.ravel(), sign * v.ravel()], 1)) / sc).astype(int)
            xy = np.clip(xy, 0, [gray.shape[1] - 1, gray.shape[0] - 1])
            return float(np.median(gray[xy[:, 1], xy[:, 0]]))

        diff = brightness(1) - brightness(-1)
        if self.pose is None:     # new fish: if unsure, assume the belly is downwards
            self.shade = diff
            self.belly_up = bool(pose[-1, 0] < pose[0, 0])
        else:
            self.shade = .7 * self.shade + .3 * diff
        if abs(self.shade) > 6:   # only change when the difference is clear
            self.belly_up = self.shade < 0


def warp(pose, uv, flip=False):
    """Model coords -> image pixels.
    u: 0 snout .. 1 tail.  v: -1 back .. +1 belly."""
    n = len(pose)
    k = np.clip(uv[:, 0] * N + .5, 0, n - 1.001)
    i = k.astype(int)
    f = (k - i)[:, None]
    a, b = pose[i], pose[i + 1]
    # which way the body points here, and the normal (sideways) direction
    d = pose[np.minimum(n - 1, i + 3), :2] - pose[np.maximum(0, i - 2), :2]
    d = d / np.maximum(np.hypot(*d.T), 1e-6)[:, None]
    nrm = np.stack([-d[:, 1], d[:, 0]], 1)    # one fixed side; flip picks the other
    if flip:
        nrm = -nrm
    centre = a[:, :2] + (b[:, :2] - a[:, :2]) * f
    half = a[:, 2] + (b[:, 2] - a[:, 2]) * f[:, 0]
    return centre + nrm * (uv[:, 1] * half)[:, None]


# ---------- drawing helpers for the anatomy -----------------------------
# Everything is drawn in model coords (u along the fish, v across it).

def oval(u, v, ru, rv):
    t = np.arange(36) / 36 * 6.2832
    return np.stack([u + np.cos(t) * ru, v + np.sin(t) * rv], 1)


def curve(a, b, c):
    t = np.linspace(0, 1, 11)[:, None]
    return (1 - t) ** 2 * np.array(a) + 2 * t * (1 - t) * np.array(b) + t * t * np.array(c)


def backbone(u):
    """Height (v) of the backbone at position u. It sits high up front
    and runs along the middle toward the tail."""
    return -.2 + .2 * np.clip((np.asarray(u, float) - .25) / .45, 0, 1)


def band(u0, u1, top, bottom, n=30):
    """A closed shape between two edges. top/bottom are functions of u."""
    u = np.linspace(u0, u1, n)
    return np.vstack([np.stack([u, top(u)], 1),
                      np.stack([u[::-1], bottom(u)[::-1]], 1)])


class Shapes:
    """A pile of lines, blobs and dots. They are mapped and drawn in big
    batches, which is much faster than one at a time."""
    def __init__(self):
        self.items = []  # (points, kind, thickness, rgb, closed)
        self.pts = None

    def line(self, pts, width, rgb, strength=1.0, closed=False):
        rgb = tuple(np.array(rgb) * strength)
        self.items.append((np.asarray(pts, float), "line", width, rgb, closed))

    def blob(self, pts, rgb):
        rgb = np.array(rgb)
        self.items.append((np.asarray(pts, float), "fill", 0, tuple(rgb * .38), True))
        self.line(pts, 1.5, rgb, .95, True)       # glowing edge

    def dot(self, u, v, radius, rgb):
        self.items.append((np.array([[u, v]], float), "dot", radius, tuple(rgb), False))

    def draw(self, pose, flip, lines_img, fills_img, gray, scale):
        if self.pts is None:                       # first time: sort into groups
            self.pts = np.vstack([it[0] for it in self.items])
            self.cuts = np.cumsum([len(it[0]) for it in self.items])[:-1]
            self.groups = {}
            for i, (_, kind, width, rgb, closed) in enumerate(self.items):
                key = (kind, width, tuple(np.round(rgb, 1)), closed)
                self.groups.setdefault(key, []).append(i)
        xy = np.round(warp(pose, self.pts, flip)).astype(np.int32)
        polys = np.split(xy, self.cuts)
        for (kind, width, rgb, closed), ids in self.groups.items():
            r, g, b = rgb
            if gray:                               # film look = no colour
                r = g = b = min(255, (.3 * r + .59 * g + .11 * b) * 1.3)
            color = (float(b), float(g), float(r))  # opencv uses BGR
            thick = max(1, round(width * scale))
            if kind == "fill":
                cv2.fillPoly(fills_img, [polys[i] for i in ids], color, cv2.LINE_AA)
            elif kind == "line":
                cv2.polylines(lines_img, [polys[i] for i in ids], closed,
                              color, thick, cv2.LINE_AA)
            else:
                for i in ids:
                    cx, cy = int(polys[i][0][0]), int(polys[i][0][1])
                    cv2.circle(lines_img, (cx, cy), thick, color, -1, cv2.LINE_AA)


# ---------- the anatomy, one function per layer -------------------------
# (Static ones are built once and reused. Moving ones get the time t.)

WHITE, FAINT = (225, 245, 255), (190, 230, 255)


@functools.lru_cache(None)
def skull():
    s = Shapes()
    # braincase, jaws
    s.line([[.003, .03], [.07, -.35], [.16, -.58], [.235, -.28],
            [.2, 0], [.12, .12], [.06, .2], [.008, .12]], 2, WHITE, .92, True)
    s.line(curve([.008, .12], [.08, .55], [.17, .42]), 2.5, WHITE, .92)  # lower jaw
    s.line(curve([.02, .02], [.09, .02], [.2, -.2]), 1.4, WHITE, .92)    # upper jaw
    # eye socket + eyeball
    s.line(oval(.095, -.14, .027, .2), 2.5, WHITE, .92, True)
    s.blob(oval(.095, -.14, .012, .09), (150, 220, 255))
    # gill cover bones
    s.line(curve([.17, -.5], [.27, .05], [.15, .72]), 2, WHITE, .92)
    s.line(curve([.2, -.35], [.285, .1], [.2, .78]), 1.3, WHITE, .92)
    for i in range(4):                             # 4 rays under the gill cover
        s.line(curve([.12 + i * .015, .45 + i * .02], [.15 + i * .015, .62],
                     [.19 + i * .012, .72 + i * .01]), 1, FAINT, .6)
    s.line(curve([.235, .25], [.255, .5], [.235, .8]), 1.8, WHITE, .8)  # shoulder bone
    return s


@functools.lru_cache(None)
def spine():
    s = Shapes()
    for i in range(44):                            # bangus has ~44 vertebrae
        u = .235 + i * .0137
        v = float(backbone(u))
        s.line([[u, v - .065], [u + .009, v - .05], [u + .009, v + .05],
                [u, v + .065]], 1.5, WHITE, .92, True)
        s.line(curve([u, v - .06], [u + .012, -.5], [u + .04, -.84]),
               1.1, WHITE, .92)                    # spine on top
        if i >= 24:                                # spine underneath (tail half)
            s.line(curve([u, v + .06], [u + .015, .55], [u + .04, .84]),
                   1.1, WHITE, .92)
    for k in range(5):                             # tail support bones
        s.line([[.83, 0], [.86, -.1 + k * .05]], 1.4, WHITE, .9)
    return s


@functools.lru_cache(None)
def ribs():
    s = Shapes()
    for i in range(2, 24):
        u = .235 + i * .0137
        v = float(backbone(u))
        s.line(curve([u, v + .06], [u - .004, .55], [u + .028, .84]), 1.1, WHITE, .85)
    return s


@functools.lru_cache(None)
def fine_bones():
    """The thin 'tinik' bangus is famous for."""
    s = Shapes()
    for i in range(36):
        u = .235 + i * .0137
        v = float(backbone(u))
        s.line(curve([u, v - .05], [u + .05, v - .45], [u + .12, -.78]), .6, FAINT, .32)
        if i > 5:
            s.line(curve([u, v + .05], [u + .06, .45], [u + .12, .74]), .6, FAINT, .32)
        if 3 < i < 30:                             # small Y-shaped branch
            s.line([[u + .09, -.66], [u + .12, -.6]], .6, FAINT, .3)
    return s


@functools.lru_cache(None)
def fins():
    s = Shapes()
    for i in range(17):                            # tail fin (forked)
        v = -.95 + i * .119
        s.line(curve([.84, v * .18], [.91, v * .5],
                     [.995 - .07 * (1 - abs(v)), v * .94]), 1, WHITE, .92)
    for i in range(10):
        s.line([[.42 + i * .011, -.82], [.46 + i * .016, -.99]], 1, FAINT, .6)  # back fin
        s.line([[.25 + i * .003, .55], [.32 + i * .008, .7 + i * .025]], 1, FAINT, .6)
        if i < 7:
            s.line([[.7 + i * .01, .78], [.73 + i * .015, .98]], 1, FAINT, .6)  # anal fin
            s.line([[.5 + i * .003, .85], [.55 + i * .008, .98]], 1, FAINT, .6)  # belly fin
    for i in range(5):                             # bones holding the back fin up
        u = .43 + i * .022
        s.line([[u, float(backbone(u)) - .07], [u, -.8]], .8, FAINT, .5)
    return s


@functools.lru_cache(None)
def muscle():
    """The zig-zag blocks of meat along the body."""
    s = Shapes()
    red = (235, 120, 100)
    for j in range(33):
        u = .21 + j * .0185
        s.line(curve([u + .05, -.92], [u + .03, -.45], [u, -.02]), 1, red, .45)
        s.line(curve([u, .02], [u + .03, .45], [u + .05, .92]), 1, red, .45)
    u = np.linspace(.2, .84, 20)
    s.line(np.stack([u, backbone(u)], 1), 1, red, .45)  # middle divider
    return s


@functools.lru_cache(None)
def gut():
    s = Shapes()
    s.line(curve([.2, .5], [.26, .42], [.33, .38]), 3, (255, 150, 90), .8)  # food pipe
    s.blob(oval(.32, .4, .055, .2), (205, 105, 80))      # liver
    s.blob(oval(.375, .58, .04, .12), (205, 105, 80))    # liver, 2nd lobe
    s.blob(oval(.37, .42, .03, .13), (255, 150, 90))     # stomach
    s.blob(oval(.35, .66, .012, .04), (130, 230, 130))   # gall bladder
    i = np.arange(91)
    for r in range(3):                                   # long coiled intestine
        wiggle = np.sin(i * .55 + r * 2) * .075
        s.line(np.stack([.4 + i / 90 * .29, .4 + r * .15 - r * i / 900 + wiggle], 1),
               4, (255, 185, 80), .8)
    s.line([[.69, .62], [.72, .86]], 3, (255, 185, 80), .8)   # end of the gut
    return s


@functools.lru_cache(None)
def bladder():
    top = lambda u: backbone(u) + .125
    thick = lambda u: .22 * np.sin(np.pi * (u - .27) / .4) ** .6
    s = Shapes()
    s.blob(band(.27, .67, top, lambda u: top(u) + thick(u)), (120, 230, 255))
    return s


@functools.lru_cache(None)
def repro():
    s = Shapes()
    pale = (170, 90, 90)
    s.blob(band(.24, .7, lambda u: backbone(u) + .06,
                lambda u: backbone(u) + .1), pale)                  # kidney
    wide = lambda u: .055 * np.sin(np.pi * (u - .4) / .27) ** .6
    s.blob(band(.4, .67, lambda u: .31 - wide(u), lambda u: .31 + wide(u)),
           (255, 170, 220))                                         # gonad
    return s


@functools.lru_cache(None)
def gills():
    s = Shapes()
    for i in range(4):                             # gill arches + feathery filaments
        arch = curve([.17 + i * .016, -.4], [.25 + i * .016, .12], [.15 + i * .016, .66])
        s.line(arch, 3, (255, 85, 105), .9)
        for x, y in arch[1:-1]:
            s.line([[x, y], [x + .03, y - .03]], .8, (255, 120, 130), .7)
            s.line([[x, y], [x + .03, y + .03]], .8, (255, 120, 130), .7)
    return s


def heart(t):
    s = Shapes()
    beat = 1 + .14 * max(0, np.sin(t * 8))
    s.blob(oval(.235, .68, .02 * beat, .075 * beat), (255, 60, 90))   # ventricle
    s.blob(oval(.212, .58, .012, .04), (255, 90, 120))                # atrium
    return s


def aorta_path():
    """Where blood travels: heart -> gills -> main artery -> tail."""
    front = curve([.235, .62], [.17, .35], [.22, .0])
    u = np.linspace(.22, .83, 40)
    return np.vstack([front[:-1], np.stack([u, backbone(u) + .075], 1)])


@functools.lru_cache(None)
def vessels():
    s = Shapes()
    path = aorta_path()
    red = (255, 70, 70)
    s.line(path, 1.6, red, .8)
    for u in (.3, .36, .43, .5, .57, .64):         # small branches down to the gut
        s.line(curve([u, float(backbone(u)) + .075], [u + .02, .3], [u + .03, .5]),
               .8, red, .6)
    return s


def blood_dots(t):
    path = aorta_path()
    length = np.r_[0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
    s = Shapes()
    for k in range(28):
        d = ((t * .25 + k / 28) % 1) * length[-1]  # position along the path
        s.dot(np.interp(d, length, path[:, 0]), np.interp(d, length, path[:, 1]),
              2, (255, 235, 235))
    return s


@functools.lru_cache(None)
def nerves():
    s = Shapes()
    gold = (255, 235, 120)
    s.blob(oval(.12, -.42, .025, .07), (255, 210, 120))    # forebrain
    s.blob(oval(.155, -.43, .03, .09), (255, 210, 120))    # eye-signal part
    s.blob(oval(.19, -.4, .02, .08), (255, 210, 120))      # balance part
    s.line(curve([.095, -.2], [.1, -.32], [.135, -.4]), 1, gold, .8)  # eye nerve
    u = np.linspace(.21, .83, 30)
    s.line(np.stack([u, backbone(u) - .075], 1), 1.4, gold, .9)       # spinal cord
    for i in range(2, 43, 2):                      # nerves branching off the cord
        x = .235 + i * .0137
        s.line(curve([x, float(backbone(x)) - .075], [x + .02, backbone(x) - .22],
                     [x + .05, backbone(x) - .36]), .7, gold, .5)
    side = lambda x: -.15 * np.clip((.8 - x) / .55, 0, 1)             # side-line organ
    for x in np.arange(.2, .82, .02):
        s.line([[x, side(x)], [x + .009, side(x + .009)]], 2, (160, 255, 200), .9)
    return s


@functools.lru_cache(None)
def scales():
    s = Shapes()
    for row, v in enumerate(np.arange(-.75, .8, .17)):
        for u in np.arange(.24 + (row % 2) * .014, .84, .028):
            s.line([[u, v - .06], [u + .013, v], [u, v + .06]], .7, (140, 200, 255), .5)
    return s


# name on the panel, the key to toggle it, and what it draws
LAYERS = [
    ("skull", "1", "Skull & jaw", [skull]),
    ("spine", "2", "Backbone", [spine]),
    ("ribs", "3", "Ribs", [ribs]),
    ("fine", "4", "Fine bones (tinik)", [fine_bones]),
    ("fins", "5", "Fins", [fins]),
    ("muscle", "6", "Muscle", [muscle]),
    ("gut", "7", "Liver & gut", [gut]),
    ("bladder", "8", "Swim bladder", [bladder]),
    ("heart", "9", "Heart & gills", [gills, heart]),
    ("blood", "0", "Blood flow", [vessels, blood_dots]),
    ("nerves", "n", "Brain & nerves", [nerves]),
    ("repro", "g", "Gonad & kidney", [repro]),
    ("scales", "k", "Scales", [scales]),
]
MOVING = {heart, blood_dots}   # these need the time to animate

# name, u, v, layer it belongs to (label hides when the layer is off)
LABELS = [
    ("Eye", .095, -.14, "skull"), ("Brain", .155, -.43, "nerves"),
    ("Kidney", .28, -.06, "repro"), ("Swim bladder", .4, -.03, "bladder"),
    ("Dorsal fin", .48, -.9, "fins"), ("Backbone", .62, -.02, "spine"),
    ("Caudal fin", .93, -.5, "fins"),
    ("Gills", .2, .3, "heart"), ("Heart", .235, .68, "heart"),
    ("Liver", .32, .5, "gut"), ("Gonad", .52, .31, "repro"),
    ("Intestine", .6, .62, "gut"),
]


def draw_labels(img, pose, flip, on):
    H, W = img.shape[:2]
    size = .42 * W / 960
    count = {"top": 0, "bottom": 0}
    for name, u, v, layer in sorted(LABELS, key=lambda l: l[1]):
        x, y = warp(pose, np.array([[u, v]]), flip)[0]
        side = "bottom" if v > .1 else "top"
        row = count[side] % 3
        count[side] += 1
        if not on[layer]:
            continue
        ty = int(((420 + row * 28) if side == "bottom" else (46 + row * 28)) * H / 540)
        (tw, th), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, size, 1)
        tx = int(max(8, min(W - 8 - tw, x - tw / 2)))
        end = ty - th - 4 if side == "bottom" else ty + 6
        px, py = int(x), int(y)
        cv2.line(img, (px, py), (tx + tw // 2, end), (255, 225, 180), 1, cv2.LINE_AA)
        cv2.rectangle(img, (px - 2, py - 2), (px + 2, py + 2), (255, 220, 150), -1)
        cv2.putText(img, name, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, size,
                    (255, 255, 255), 1, cv2.LINE_AA)


# ---------- drawing the X-ray ------------------------------------------

@functools.lru_cache(None)
def grain_noise(W, H):
    return np.random.default_rng(1).integers(0, 34, (H + 80, W + 80), dtype=np.uint8)


@functools.lru_cache(None)
def vignette(W, H):
    """Dark corners + faint scan lines, for the sci-fi screen look."""
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    d = ((x - W / 2) / (W / 2)) ** 2 + ((y - H / 2) / (H / 2)) ** 2
    v = np.clip(1 - .28 * d, 0, 1)
    v[::3] *= .94
    return cv2.merge([(v * 255).astype(np.uint8)] * 3)


def scanner(img, t):
    """A bright band that sweeps left to right."""
    W = img.shape[1]
    x = (t * 260) % 1200 - 120
    x, half = x * W / 960, 230 * W / 960
    fade = np.full(W, .4, np.float32)
    fade[int(max(0, x - half)):int(max(0, min(W, x + half)))] = 1
    out = (img * fade[None, :, None]).astype(np.uint8)
    edge = int(x + half)
    if 0 <= edge < W - 1:
        strip = out[:, edge:edge + 2]
        out[:, edge:edge + 2] = cv2.add(strip, np.array([90, 70, 20], np.uint8))
    return out


def render(frame, pose, mask, o, t):
    H, W = frame.shape[:2]
    film = o["look"] == "film"
    lines = np.zeros_like(frame)
    fills = np.zeros_like(frame)
    for layer, _, _, builders in LAYERS:
        if o["on"][layer]:
            for make in builders:
                shapes = make(t) if make in MOVING else make()
                shapes.draw(pose, o["flip_belly"], lines, fills, film, W / 960)
    xray = cv2.add(lines, fills)

    # glow: blur a small copy, then add it back
    tiny = cv2.resize(xray, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    glow = cv2.GaussianBlur(tiny, (0, 0), 3)
    glow = cv2.resize(glow, (W, H), interpolation=cv2.INTER_LINEAR)
    xray = cv2.addWeighted(xray, 1, glow, .22 if film else .55, 0)

    amount = (mask.astype(np.float32) * o["strength"]).astype(np.uint8)
    amount = cv2.merge([amount] * 3)
    dark = cv2.convertScaleAbs(frame, alpha=1 - o["darken"])  # dim the real picture

    if film:
        # real fish pixels become soft tissue: inverted, dim, grey
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        tissue = cv2.convertScaleAbs(gray, alpha=-.38, beta=255 * .38)
        x = cv2.add(cv2.add(tissue, 14), xray[:, :, 0])
        gx, gy = np.random.randint(0, 80, 2)
        x = cv2.add(x, grain_noise(W, H)[gy:gy + H, gx:gx + W] // 4)  # film grain
        xray = cv2.merge([x, x, x])
        if o["scan"]:
            xray = scanner(xray, t)
        keep = cv2.multiply(dark, cv2.subtract(255, amount), scale=1 / 255)
        out = cv2.add(keep, cv2.multiply(xray, amount, scale=1 / 255))
    else:  # blue hologram
        tint = np.empty_like(frame)
        tint[:] = (190, 110, 30)
        out = cv2.add(dark, cv2.multiply(tint, amount, scale=.35 / 255))
        if o["scan"]:
            xray = scanner(xray, t)
        cast = np.array([1.0, .85, .55], np.float32)  # push colours toward blue
        blue = cv2.multiply(xray, cast, dtype=cv2.CV_8U)
        out = cv2.add(out, cv2.multiply(blue, amount, scale=1 / 255))

    if o["labels"]:
        draw_labels(out, pose, o["flip_belly"], o["on"])
    return out


# ---------- the high-tech screen: overlay + side panel ------------------

ACCENT = (240, 220, 70)   # bright cyan (BGR)
DIM = (150, 130, 95)
TEXT = (232, 226, 214)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def measure(pose, quality, px_per_cm):
    """Numbers we can really measure from the picture."""
    xy = pose[:, :2]
    length = float(np.hypot(*np.diff(xy, axis=0).T).sum())
    depth = float(pose[1:-1, 2].max() * 2)
    d = xy[-1] - xy[0]
    tilt = float(np.degrees(np.arctan2(d[1], d[0])))
    unit, k = ("cm", 1 / px_per_cm) if px_per_cm else ("px", 1)
    return dict(length=f"{length * k:.1f} {unit}", depth=f"{depth * k:.1f} {unit}",
                ratio=f"{length / max(depth, 1):.1f} : 1", tilt=f"{tilt:+.1f} deg",
                track=f"{min(100, quality * 100):.0f} %")


def overlay(out, pose, t, show):
    """Corner brackets, a spinning reticle and a name tag on the fish."""
    H, W = out.shape[:2]
    k = W / 960
    if pose is None:
        return
    pad = 14 * k
    x0 = int(pose[:, 0].min() - pad)
    x1 = int(pose[:, 0].max() + pad)
    y0 = int((pose[:, 1] - pose[:, 2]).min() - pad)
    y1 = int((pose[:, 1] + pose[:, 2]).max() + pad)
    n = int(22 * k)
    for x, y, dx, dy in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        cv2.line(out, (x, y), (x + dx * n, y), ACCENT, 2, cv2.LINE_AA)
        cv2.line(out, (x, y), (x, y + dy * n), ACCENT, 2, cv2.LINE_AA)
    cx, cy = int(pose[N // 2 + 1, 0]), int(pose[N // 2 + 1, 1])
    a = int(t * 140) % 360
    r = int(20 * k)
    for start in (a, a + 180):
        cv2.ellipse(out, (cx, cy), (r, r), 0, start, start + 70, ACCENT, 2, cv2.LINE_AA)
    cv2.circle(out, (cx, cy), 2, ACCENT, -1, cv2.LINE_AA)
    tag = f"SUBJECT 01  |  TRACK {show['track']}"
    cv2.putText(out, tag, (x0, max(16, y0 - 8)), FONT, .42 * k, ACCENT, 1, cv2.LINE_AA)


def side_panel(H, o, show, fps, rects, x_offset, k, finder="colour", det_ms=None):
    """Right-hand control panel. Also records where each toggle row is."""
    w = int(236 * k)
    p = np.full((H, w, 3), (20, 14, 10), np.uint8)
    cv2.line(p, (0, 0), (0, H), ACCENT, 1)
    put = lambda s, x, y, c=TEXT, sz=.42: cv2.putText(
        p, s, (int(x * k), int(y * k)), FONT, sz * k, c, 1, cv2.LINE_AA)
    put("BANGUS X-RAY", 14, 26, ACCENT, .62)
    put("illustrative anatomy model", 14, 42, DIM, .38)

    put("LAYERS  (click or press key)", 14, 66, DIM, .38)
    rects.clear()
    for i, (layer, key, name, _) in enumerate(LAYERS):
        y = 74 + i * 19
        on = o["on"][layer]
        box = (int(14 * k), int((y + 3) * k)), (int(26 * k), int((y + 15) * k))
        cv2.rectangle(p, *box, ACCENT if on else DIM, -1 if on else 1)
        put(f"[{key.upper()}]", 34, y + 13, DIM)
        put(name, 66, y + 13, TEXT if on else DIM)
        rects.append((layer, x_offset, int(y * k), x_offset + w, int((y + 19) * k)))

    y = 74 + len(LAYERS) * 19 + 12
    put("MEASUREMENTS", 14, y + 4, DIM, .38)
    for i, (label, key) in enumerate([("Body length", "length"), ("Max depth", "depth"),
                                      ("Length : depth", "ratio"), ("Tilt", "tilt")]):
        put(label, 14, y + 22 + i * 17)
        put(show[key], 128, y + 22 + i * 17, ACCENT)
    y += 22 + 4 * 17 + 8
    put("SYSTEM", 14, y + 4, DIM, .38)
    put(f"{fps:.0f} fps   look: {o['look']}", 14, y + 22)
    put(f"finder: {finder}" + (f"  {det_ms:.0f} ms" if det_ms is not None else ""),
        14, y + 36, DIM, .36)
    put("keys: T labels  Z scan  L look", 14, y + 52, DIM, .36)
    put("F/V flip  B bg  R reset  A all", 14, y + 67, DIM, .36)
    put("P pause  C save  H hud  Q quit", 14, y + 82, DIM, .36)
    return p


# ---------- main loop ---------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--video")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--list-cameras", action="store_true", help="test camera indexes 0-5 and exit")
    ap.add_argument("--width", type=int, default=960, help="smaller = faster")
    ap.add_argument("--look", choices=["film", "blue"], default="film")
    ap.add_argument("--px-per-cm", type=float, default=0,
                    help="pixels per cm (at --width) to show real sizes")
    ap.add_argument("--model", help="YOLO segmentation weights (.pt) trained on bangus; "
                    "without it the old colour method is used")
    ap.add_argument("--conf", type=float, default=.6, help="detector confidence threshold")
    ap.add_argument("--imgsz", type=int, default=416,   # CHANGED: 640 -> 416, faster on CPU
                    help="detector input size (smaller = faster)")
    ap.add_argument("--device", help="detector device, e.g. cpu, 0, mps")
    ap.add_argument("--belly", help="belly-side classifier weights from belly_side.py train")
    args = ap.parse_args()
    if args.list_cameras:
        for i in range(6):
            for name in ("CAP_DSHOW", "CAP_MSMF", "CAP_ANY"):
                c = cv2.VideoCapture(i, getattr(cv2, name))
                ok = c.isOpened() and c.read()[0]
                c.release()
                if ok:
                    print(f"camera {i}: works with {name}")
                    break
            else:
                print(f"camera {i}: not available")
        return

    cap = open_source(args)
    # CHANGED: threaded detector with mask clean-up (bangus_detect.py)
    detector = (AsyncYolo(args.model, args.conf, args.imgsz, device=args.device)
                if args.model else None)
    tracker = Tracker(detector)
    if args.belly:
        from belly_side import BellySide
        tracker.belly_model = BellySide(args.belly)
    o = dict(labels=True, scan=False, look=args.look, strength=.9, darken=.45,
             flip_belly=False, on={layer: True for layer, *_ in LAYERS})
    o["on"]["scales"] = o["on"]["muscle"] = False   # off at first, to keep it clean
    flip_head, hud, paused = False, True, False
    rects, view, frame = [], None, None
    win = "Bangus X-Ray Mirror"

    def on_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            for layer, x0, y0, x1, y1 in rects:
                if x0 <= x < x1 and y0 <= y < y1:
                    o["on"][layer] = not o["on"][layer]

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_click)
    cv2.createTrackbar("Sensitivity", win, 48, 150, lambda v: None)
    cv2.createTrackbar("Darken %", win, 45, 85, lambda v: None)
    cv2.createTrackbar("X-ray %", win, 90, 100, lambda v: None)

    t0 = time.time()
    shown, fps, last = 0, 0, time.time()
    keys = {key: layer for layer, key, *_ in LAYERS}

    while True:
        if not paused:
            t = time.time() - t0
            if cap is None:
                frame = demo_frame(t, args.width, args.width * 9 // 16)
            else:
                ok, frame = cap.read()
                if not ok and args.video:      # video ended -> loop it
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = cap.read()
                if not ok:
                    cv2.waitKey(10)
                    continue
                h, w = frame.shape[:2]
                frame = cv2.resize(frame, (args.width, args.width * h // w),
                                   interpolation=cv2.INTER_AREA)

            thr = max(1, cv2.getTrackbarPos("Sensitivity", win))
            o["darken"] = cv2.getTrackbarPos("Darken %", win) / 100
            o["strength"] = cv2.getTrackbarPos("X-ray %", win) / 100

            pose, mask = tracker.find(frame, thr)
            H, W = frame.shape[:2]
            if pose is None:
                out = cv2.convertScaleAbs(frame, alpha=1 - o["darken"])
                msg = "No fish found. Tip: remove the fish and press B to learn the empty scene."
                cv2.putText(out, msg, (20, 34), FONT, .6 * W / 960,
                            (120, 210, 255), 1, cv2.LINE_AA)
                show = dict(length="--", depth="--", ratio="--", tilt="--", track="--")
            else:
                pose = pose[::-1] if flip_head else pose
                side_flip = tracker.belly_up ^ flip_head ^ o["flip_belly"]
                out = render(frame, pose, mask, dict(o, flip_belly=side_flip), t)
                show = measure(pose, tracker.quality, args.px_per_cm)

            shown += 1
            if time.time() - last >= 1:
                fps, shown, last = shown / (time.time() - last), 0, time.time()

            if hud:
                out = cv2.multiply(out, vignette(W, H), scale=1 / 255)
                overlay(out, pose, t, show)
                if cap is not None:            # blinking LIVE badge
                    blink = int(time.time() * 1.6) % 2 == 0
                    dot = (78, 59, 255) if blink else (41, 32, 122)
                    cv2.circle(out, (W - 78, H - 26), 7, dot, -1, cv2.LINE_AA)
                    cv2.putText(out, "LIVE", (W - 64, H - 20), FONT, .5,
                                (255, 255, 255), 1, cv2.LINE_AA)
                side = side_panel(H, o, show, fps, rects, W, W / 960,
                                  "yolo" if detector else "colour",
                                  detector.last_ms if detector else None)
                view = np.hstack([out, side])
            else:
                rects.clear()
                view = out

        cv2.imshow(win, view)
        key = cv2.waitKey(1) & 0xFF
        closed = cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1
        if key in (27, ord("q")) or closed:
            break
        c = chr(key).lower() if 0 < key < 128 else ""
        if c in keys: o["on"][keys[c]] = not o["on"][keys[c]]
        elif c == "a":  # all layers on, or all off if they are already on
            state = not all(o["on"].values())
            o["on"] = {layer: state for layer in o["on"]}
        elif c == "t": o["labels"] = not o["labels"]
        elif c == "z": o["scan"] = not o["scan"]
        elif c == "l": o["look"] = "blue" if o["look"] == "film" else "film"
        elif c == "f": flip_head = not flip_head
        elif c == "v": o["flip_belly"] = not o["flip_belly"]
        elif c == "h": hud = not hud
        elif c == "p": paused = not paused
        elif c == "r": tracker.calib = tracker.pose = None
        elif c == "b" and frame is not None:
            # take a picture of the empty table (take the fish away first!)
            small = cv2.resize(frame, (320, 320 * frame.shape[0] // frame.shape[1]),
                               interpolation=cv2.INTER_AREA)
            tracker.calib = cv2.GaussianBlur(small, (3, 3), 0).astype(np.float32)
            tracker.pose = None
        elif c == "c":
            cv2.imwrite(f"xray_{time.strftime('%H%M%S')}.png", view)

    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()