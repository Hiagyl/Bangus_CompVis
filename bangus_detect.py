"""Faster, stricter fish finder for bangus_xray.py. Put it next to that file.

What it fixes
  1. Speed: YOLO runs in a background thread, so drawing never waits for it.
  2. Bad masks: if YOLO returns a block (a whole photo / cutting board / person)
     instead of a fish, the mask is cleaned up by colour, or rejected.
  3. Head/tail: the head is the thick end of the mask, not "whatever is on the left".
  4. NEW: dark / dim frames are brightened (gamma + CLAHE) before detection.

Use it:
    from bangus_detect import AsyncYolo, orient_pose
"""
import os
import threading
import time

import cv2
import numpy as np

SMALL = 256  # width used for the cheap shape checks


# ---------- NEW: dark-frame enhancement ---------------------------------

def enhance(frame, target=115, clip=2.5):
    """Lift dim frames (gamma) and boost local contrast (CLAHE) on lightness only.
    Output has the same size as the input, so polygon coordinates still line up.
    Bright frames are left almost untouched (only a mild CLAHE)."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l = lab[..., 0]
    mean = max(float(l.mean()), 1.0)
    if mean < target:
        g = float(np.clip(np.log(target / 255) / np.log(mean / 255), 0.4, 1.0))
        lut = (255 * (np.arange(256) / 255) ** g).astype(np.uint8)
        l = cv2.LUT(l, lut)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(l)
    lab[..., 0] = l
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


# ---------- shape checks ------------------------------------------------

def shape_stats(mask):
    """(rectangularity, aspect, solidity) of the biggest blob in a 0/1 mask.
    A fish fills ~0.55-0.8 of its tilted bounding box. A photo or board fills ~0.95."""
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return 1.0, 1.0, 0.0
    c = max(cs, key=cv2.contourArea)
    area = cv2.contourArea(c)
    (_, _), (rw, rh), _ = cv2.minAreaRect(c)
    hull = cv2.contourArea(cv2.convexHull(c))
    return (area / max(rw * rh, 1),
            max(rw, rh) / max(min(rw, rh), 1),
            area / max(hull, 1))


def refine_blocky(small, mask, k=4):
    """The mask covers a board/photo AND the fish. Split its pixels into colour
    groups and drop the groups that own the mask's edge (the board).
    Returns a 0/1 mask of what is left, or None.
    (k is 4 now: more groups keep a dark tail apart from a dark background.)"""
    ys, xs = np.nonzero(mask)
    if len(ys) < 300:
        return None
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    px = lab[ys, xs].astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 12, 1.0)
    _, ids, _ = cv2.kmeans(px, k, None, crit, 2, cv2.KMEANS_PP_CENTERS)
    ids = ids.ravel()

    x, y, bw, bh = cv2.boundingRect(mask)
    edge = max(3.0, 0.08 * min(bw, bh))
    ring = cv2.distanceTransform(mask, cv2.DIST_L2, 3)[ys, xs] < edge
    if ring.sum() < 20:
        return None

    keep = np.zeros(k, bool)
    for j in range(k):
        mine = ids == j
        share = (mine & ring).sum() / ring.sum()   # how much of the edge this colour owns
        keep[j] = share < 0.2 and mine.sum() > 0.05 * len(ids)
    if not keep.any() or keep.all():
        return None

    fish = np.zeros_like(mask)
    fish[ys, xs] = keep[ids].astype(np.uint8)
    fish = cv2.morphologyEx(fish, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    fish = cv2.morphologyEx(fish, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    cs, _ = cv2.findContours(fish, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    out = np.zeros_like(mask)
    cv2.drawContours(out, [max(cs, key=cv2.contourArea)], -1, 1, -1)  # biggest blob, holes filled
    return out


def _waist(wd):
    """How much the body pinches in and widens again near the first end.
    A tail does (thin stalk, then forked fin). A head does not."""
    return max(wd[:i].max() - wd[i] for i in range(3, 13))


def orient_pose(pose, prev=None):
    """Return pose with the head first (the tail is the end with the waist)."""
    wd = pose[1:-1, 2]
    score = (_waist(wd[::-1]) - _waist(wd)) / max(wd.max(), 1e-6)   # > 0: tail is last
    if abs(score) > .04:
        return pose if score > 0 else pose[::-1]
    if prev is not None:      # unclear: keep the same end as the head as last frame
        keep = np.hypot(*(pose[0, :2] - prev[0, :2]))
        swap = np.hypot(*(pose[-1, :2] - prev[0, :2]))
        return pose[::-1] if swap < keep else pose
    u = (np.arange(len(wd)) + .5) / len(wd)       # first frame: thick end is the head
    return pose if (wd * u).sum() / max(wd.sum(), 1e-6) < .5 else pose[::-1]


# ---------- the detector ------------------------------------------------

class AsyncYolo:
    """Same call as YoloDetector: detector(frame) -> (polygon, confidence).
    It returns instantly with the newest finished result (at most a frame or two old).

    Changed defaults for dark scenes: conf .25 (was .4), imgsz 640 (was 416),
    min_aspect 1.8 (was 2.0), max_rect .90 (was .86), enhance=True."""

    def __init__(self, weights, conf=.25, imgsz=640, classes=None, device=None,
                 hold=.3, min_aspect=1.8, max_rect=.90, min_hits=4, enhance=True):
        try:
            from ultralytics import YOLO, YOLOE
        except ImportError:
            raise SystemExit("--model needs ultralytics:  pip install -U ultralytics")
        if os.path.basename(weights).lower().startswith("yoloe"):
            # ready-made model that finds things by name: no training needed
            self.model = YOLOE(weights)              # downloads itself the first time
            self.model.set_classes(["fish"], self.model.get_text_pe(["fish"]))
        else:
            if not os.path.exists(weights):
                raise SystemExit(f"Model file not found: {weights}")
            self.model = YOLO(weights)
        if self.model.task != "segment":
            raise SystemExit("The model must be a segmentation model (yolo11n-seg.pt ...)")
        self.conf, self.imgsz, self.classes, self.device = conf, imgsz, classes, device
        self.hold, self.min_aspect, self.max_rect = hold, min_aspect, max_rect
        self.min_hits, self._hits = min_hits, 0   # detections in a row before we believe it
        self.enhance = enhance
        self.last_ms = 0.0

        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._frame = None
        self._result = (None, 0.0)
        self._good_t = 0.0
        threading.Thread(target=self._loop, daemon=True).start()

    def __call__(self, frame):
        with self._lock:
            self._frame = frame.copy()      # newest frame wins; older ones are dropped
            res = self._result
        self._wake.set()
        return res

    # -- worker thread --
    def _loop(self):
        while True:
            self._wake.wait()
            self._wake.clear()
            with self._lock:
                frame, self._frame = self._frame, None
            if frame is None:
                continue
            t = time.perf_counter()
            try:
                poly, conf = self._detect(frame)
            except Exception as e:           # do not let the thread die silently
                print("detector error:", e)
                poly, conf = None, 0.0
            self.last_ms = (time.perf_counter() - t) * 1000
            now = time.time()
            with self._lock:
                if poly is not None:
                    self._hits += 1
                    if self._hits >= self.min_hits:    # one-frame ghosts never get shown
                        self._result, self._good_t = (poly, conf), now
                elif now - self._good_t > self.hold:   # short blink-outs keep the last fish
                    self._result, self._hits = (None, 0.0), 0

    def _detect(self, frame):
        if self.enhance:
            frame = enhance(frame)           # same size, so polygons still fit the original
        r = self.model.predict(frame, conf=self.conf, imgsz=self.imgsz,
                               classes=self.classes, device=self.device, verbose=False)[0]
        if r.masks is None or len(r.masks.xy) == 0:
            return None, 0.0
        scores = r.boxes.conf.cpu().numpy()
        for i in np.argsort(-scores):        # best first; fall back to the next if rejected
            if len(r.masks.xy[i]) < 3:
                continue
            poly = self._check(frame, r.masks.xy[i].astype(np.float32))
            if poly is not None:
                return poly, float(scores[i])
        return None, 0.0

    def _check(self, frame, poly):
        h, w = frame.shape[:2]
        s = SMALL / w
        shape = (int(round(h * s)), SMALL)
        mask = np.zeros(shape, np.uint8)
        cv2.fillPoly(mask, [np.round(poly * s).astype(np.int32)], 1)

        rect, aspect, _ = shape_stats(mask)
        if rect <= self.max_rect and aspect >= self.min_aspect:
            return poly                      # looks like a fish already

        small = cv2.resize(frame, (SMALL, shape[0]), interpolation=cv2.INTER_AREA)
        fish = refine_blocky(small, mask)
        if fish is None:
            return None
        rect, aspect, _ = shape_stats(fish)
        if rect > self.max_rect or aspect < self.min_aspect:
            return None
        cs, _ = cv2.findContours(fish, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return max(cs, key=cv2.contourArea).reshape(-1, 2).astype(np.float32) / s
