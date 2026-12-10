"""Belly-side classifier: tells the X-ray which way up the fish really is.

It looks at a small picture of the fish that has been ROTATED so the head is on
the left, and answers "belly down" or "belly up". The overlay is then flipped to match.

Put this file next to bangus_xray.py and bangus_detect.py. Needs: pip install ultralytics

  1. Build the training pictures from your Roboflow download (segmentation labels):
         python belly_side.py build --data Non-Dagupan-Bangus-1 --out belly_data
     Open belly_data/preview_down.jpg and preview_up.jpg and CHECK them:
       preview_down.jpg must show fish with the head on the left and the belly DOWN
       preview_up.jpg   must show fish with the head on the left and the belly UP

  2. Train (a minute or two on CPU):
         python belly_side.py train --data belly_data

  3. Try it on any picture:
         python belly_side.py test --weights runs/classify/belly/weights/best.pt --image fish.jpg

  4. Use it in the app:
         python bangus_xray.py --model <bangus best.pt> --belly runs/classify/belly/weights/best.pt

How the labels are made without any extra labelling work
  Most of your photos show the fish the right way up (belly down in the picture).
  For such a photo, after turning the fish so its head points left:
      head already on the left   -> belly down  ("down")
      head on the right          -> the turn makes it belly up  ("up")
  Every picture is also flipped top-to-bottom to make an extra example with the
  opposite label. Photos where the fish is steeper than 45 degrees are skipped,
  because we cannot be sure which way up they are.
"""
import argparse
import random
from pathlib import Path

import cv2
import numpy as np

from bangus_detect import orient_pose

N = 32          # same number of slices as bangus_xray.py
CROP = 128      # the classifier sees a CROP x CROP picture
EXT = {".jpg", ".jpeg", ".png", ".bmp"}
CLASSES = ("down", "up")


# ---------- geometry (used for training AND live) ----------------------

def pose_from_mask(mask):
    """0/1 mask -> pose (N+2 rows of x, y, half width), head first. Or None.
    Same method as Tracker.find in bangus_xray.py."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 200:
        return None
    cx, cy = xs.mean(), ys.mean()
    dx, dy = xs - cx, ys - cy
    ang = .5 * np.arctan2(2 * (dx * dy).sum(), (dx * dx).sum() - (dy * dy).sum())
    co, si = np.cos(ang), np.sin(ang)
    u = dx * co + dy * si
    v = -dx * si + dy * co
    lo, hi = u.min(), u.max()
    if hi - lo < 10:
        return None
    k = np.minimum(N - 1, ((u - lo) / (hi - lo) * N).astype(int))
    vmin = np.full(N, 1e9)
    vmax = np.full(N, -1e9)
    np.minimum.at(vmin, k, v)
    np.maximum.at(vmax, k, v)
    for i in range(1, N):
        if vmin[i] > vmax[i]:
            vmin[i], vmax[i] = vmin[i - 1], vmax[i - 1]
    w5 = np.array([1, 2, 3, 2, 1]) / 9
    smooth = lambda x: np.convolve(np.pad(x, 2, mode="edge"), w5, "valid")
    centre, half = smooth((vmin + vmax) / 2), smooth((vmax - vmin) / 2)
    uu = np.concatenate([[lo], lo + (np.arange(N) + .5) / N * (hi - lo), [hi]])
    cc = np.concatenate([centre[:1], centre, centre[-1:]])
    hh = np.concatenate([half[:1], half, half[-1:]])
    pose = np.stack([cx + uu * co - cc * si, cy + uu * si + cc * co, hh], 1)
    return orient_pose(pose)


def crop_from_pose(img, pose):
    """Turn the picture so the head is on the left, cut a square around the fish.
    Only ROTATES (never mirrors), so belly-up stays belly-up."""
    head, tail = pose[0, :2], pose[-1, :2]
    d = tail - head
    length = max(float(np.hypot(*d)), 1.0)
    angle = float(np.degrees(np.arctan2(d[1], d[0])))     # head -> tail direction
    centre = (head + tail) / 2
    M = cv2.getRotationMatrix2D((float(centre[0]), float(centre[1])), angle,
                                CROP / (length * 1.2))
    M[:, 2] += CROP / 2 - centre
    return cv2.warpAffine(img, M, (CROP, CROP), flags=cv2.INTER_AREA,
                          borderMode=cv2.BORDER_REPLICATE)


# ---------- live use ---------------------------------------------------

class BellySide:
    """belly = BellySide("best.pt");  p_up = belly(frame, pose)
    pose must be head first (what Tracker.find has). p_up near 1 = belly up."""

    def __init__(self, weights):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        if self.model.task != "classify":
            raise SystemExit("--belly needs a classification model (see belly_side.py train)")
        names = {v: k for k, v in self.model.names.items()}
        self.up = names["up"]

    def __call__(self, frame, pose):
        crop = crop_from_pose(frame, pose)
        r = self.model.predict(crop, imgsz=CROP, verbose=False)[0]
        return float(r.probs.data[self.up])


# ---------- build the dataset -----------------------------------------

def read_polys(label, w, h):
    if not label.exists():
        return []
    out = []
    for line in label.read_text().split("\n"):
        v = line.split()
        if len(v) >= 7:
            out.append(np.array(v[1:], np.float32).reshape(-1, 2) * (w, h))
    return out


def build(a):
    random.seed(0)
    root, out = Path(a.data), Path(a.out)
    counts, samples = {}, {c: [] for c in CLASSES}
    for split, name in (("train", "train"), ("valid", "val"), ("val", "val"), ("test", "test")):
        img_dir, lab_dir = root / split / "images", root / split / "labels"
        if not img_dir.exists():
            continue
        for c in CLASSES:
            (out / name / c).mkdir(parents=True, exist_ok=True)
        for p in sorted(img_dir.iterdir()):
            if p.suffix.lower() not in EXT or p.name.startswith(("neg_", "syn_")):
                continue            # skip the empty and pasted images from improve_dataset.py
            img = cv2.imread(str(p))
            if img is None:
                continue
            h, w = img.shape[:2]
            for j, poly in enumerate(read_polys(lab_dir / f"{p.stem}.txt", w, h)):
                mask = np.zeros((h, w), np.uint8)
                cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 1)
                pose = pose_from_mask(mask)
                if pose is None:
                    continue
                d = pose[-1, :2] - pose[0, :2]
                if abs(d[1]) > abs(d[0]):         # steeper than 45 degrees: not sure it is upright
                    continue
                crop = crop_from_pose(img, pose)
                label = "down" if d[0] > 0 else "up"      # head on the right -> turn makes it belly up
                other = "up" if label == "down" else "down"
                stem = f"{p.stem}_{j}"
                cv2.imwrite(str(out / name / label / f"{stem}.jpg"), crop)
                cv2.imwrite(str(out / name / other / f"{stem}_flip.jpg"), crop[::-1])  # top-bottom flip
                counts[(name, label)] = counts.get((name, label), 0) + 1
                if name == "train" and len(samples[label]) < 40:
                    samples[label].append(crop)
                    samples[other].append(crop[::-1])

    if not counts:
        raise SystemExit("No usable fish. Is --data the Roboflow folder, exported with polygon masks?")
    for c in CLASSES:                                   # contact sheets to check by eye
        tiles = random.sample(samples[c], min(32, len(samples[c])))
        rows = [np.hstack(tiles[i:i + 8] + [np.zeros_like(tiles[0])] * (8 - len(tiles[i:i + 8])))
                for i in range(0, len(tiles), 8)]
        cv2.imwrite(str(out / f"preview_{c}.jpg"), np.vstack(rows))
    print("original fish per split/class (each also has a flipped twin):")
    for k in sorted(counts):
        print("  ", k, counts[k])
    print(f"CHECK {out}/preview_down.jpg and preview_up.jpg before training.")
    if not (out / "val").exists():
        print("WARNING: no valid/ split found. Ultralytics needs a val folder: "
              f"copy some of {out}/train into {out}/val.")


# ---------- train / test ----------------------------------------------

def train(a):
    from ultralytics import YOLO
    model = YOLO(a.base)
    model.train(data=str(Path(a.data).resolve()), epochs=a.epochs, imgsz=CROP, batch=a.batch,
                name=a.name, device=a.device, patience=15,
                fliplr=0.0, flipud=0.0,        # we made both classes ourselves; a flip would lie
                degrees=8, hsv_h=.02, hsv_s=.5, hsv_v=.5, erasing=.2)
    print("weights: runs/classify/%s/weights/best.pt" % a.name)


def test(a):
    from ultralytics import YOLO
    det = YOLO(a.detector)                              # the bangus segmentation model
    img = cv2.imread(a.image)
    r = det.predict(img, conf=.3, imgsz=640, verbose=False)[0]
    if r.masks is None:
        raise SystemExit("detector found no fish")
    poly = r.masks.xy[int(r.boxes.conf.argmax())]
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 1)
    pose = pose_from_mask(mask)
    p_up = BellySide(a.weights)(img, pose)
    print(f"p(belly up) = {p_up:.2f}  ->  belly {'UP' if p_up > .5 else 'DOWN'} (head-first view)")
    cv2.imwrite("belly_test_crop.jpg", crop_from_pose(img, pose))
    print("saved belly_test_crop.jpg (what the classifier saw: head should be on the left)")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--data", required=True, help="Roboflow folder (has train/images, train/labels ...)")
    b.add_argument("--out", default="belly_data")
    t = sub.add_parser("train")
    t.add_argument("--data", default="belly_data")
    t.add_argument("--base", default="yolo11n-cls.pt")
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--name", default="belly")
    t.add_argument("--device")
    s = sub.add_parser("test")
    s.add_argument("--weights", required=True, help="belly classifier best.pt")
    s.add_argument("--detector", required=True, help="bangus segmentation best.pt")
    s.add_argument("--image", required=True)
    a = ap.parse_args()
    {"build": build, "train": train, "test": test}[a.cmd](a)


if __name__ == "__main__":
    main()