"""Fix "it sees a bangus when there is none" without collecting new fish photos.

1. Record your own scene with NO fish (about a minute each, move things around,
   include hands, tables, the floor, lights):
       python improve_dataset.py capture --out bg_train
       python improve_dataset.py capture --out bg_test      (record again, separately)
2. Add them to your Roboflow download, plus fish cut out of your old photos
   pasted onto those scenes:
       python improve_dataset.py build --data Non-Dagupan-Bangus-1 --bg bg_train
3. Retrain, then count false alarms on scenes the model never saw:
       python train_detector.py --data Non-Dagupan-Bangus-1/data.yaml --name bangus_v2
       python improve_dataset.py check --model <path to new best.pt> --bg bg_test
"""
import argparse
import random
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def images(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in EXT)


def capture(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(a.camera)
    if not cap.isOpened():
        raise SystemExit("Can't open the camera")
    n, last = 0, time.time() + 3          # 3 s to take the fish away
    while n < a.count:
        ok, frame = cap.read()
        if not ok:
            break
        if time.time() - last >= .4:
            cv2.imwrite(str(out / f"{out.name}_{n:04d}.jpg"), frame)
            n, last = n + 1, time.time()
        view = frame.copy()
        cv2.putText(view, f"NO FISH  {n}/{a.count}  (q = stop)", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        cv2.imshow("capture", view)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
    print(f"saved {n} images in {out}")


def read_polys(label, w, h):
    if not label.exists():
        return []
    polys = []
    for line in label.read_text().split("\n"):
        v = line.split()
        if len(v) >= 7:                   # class + at least 3 points (boxes are skipped)
            polys.append(np.array(v[1:], np.float32).reshape(-1, 2) * (w, h))
    return polys


def paste(fish_img, poly, bg):
    """Cut one fish out and put it on bg with random size, angle and place."""
    H, W = bg.shape[:2]
    (cx, cy), (rw, rh), _ = cv2.minAreaRect(poly.astype(np.float32))
    scale = random.uniform(.25, .7) * W / max(rw, rh, 1)
    M = cv2.getRotationMatrix2D((float(cx), float(cy)), random.uniform(0, 360), scale)
    pts = poly @ M[:, :2].T + M[:, 2]
    span = pts.max(0) - pts.min(0)
    if span[0] >= W or span[1] >= H:
        return None
    move = np.array([random.uniform(0, W - span[0]), random.uniform(0, H - span[1])]) - pts.min(0)
    M[:, 2] += move
    pts += move
    fish = cv2.warpAffine(fish_img, M, (W, H))
    alpha = np.zeros((H, W), np.float32)
    cv2.fillPoly(alpha, [np.round(pts).astype(np.int32)], 1)
    alpha = cv2.GaussianBlur(alpha, (0, 0), 1.2)[..., None]      # soft edge
    gain = random.uniform(.7, 1.2)                               # lighting change
    out = np.clip(fish * gain * alpha + bg * (1 - alpha), 0, 255).astype(np.uint8)
    return out, pts / (W, H)


def build(a):
    random.seed(0)
    root = Path(a.data) / "train"
    img_dir, lab_dir = root / "images", root / "labels"
    originals = [p for p in images(img_dir) if not p.name.startswith(("neg_", "syn_"))]
    bgs = images(a.bg)
    if not originals or not bgs:
        raise SystemExit("Need training images and background images")

    # fish-free scenes: an empty label file tells YOLO "nothing here"
    for p in bgs:
        shutil.copy(p, img_dir / f"neg_{p.name}")
        (lab_dir / f"neg_{p.stem}.txt").write_text("")

    made, target = 0, len(originals)
    for _ in range(target * 5):
        if made >= target:
            break
        src = random.choice(originals)
        img = cv2.imread(str(src))
        polys = read_polys(lab_dir / f"{src.stem}.txt", img.shape[1], img.shape[0])
        if not polys:
            continue
        res = paste(img, random.choice(polys), cv2.imread(str(random.choice(bgs))))
        if res is None:
            continue
        out, pts = res
        cv2.imwrite(str(img_dir / f"syn_{made:05d}.jpg"), out)
        (lab_dir / f"syn_{made:05d}.txt").write_text(
            "0 " + " ".join(f"{v:.6f}" for v in pts.ravel()) + "\n")
        made += 1
    print(f"added {len(bgs)} empty scenes and {made} pasted-fish images to {root}")
    if not made:
        print("WARNING: no polygon labels found. Export the dataset with segmentation masks.")


def check(a):
    from ultralytics import YOLO
    model = YOLO(a.model)
    paths = images(a.bg)
    for conf in (.4, .5, .6, .7, .8):
        bad = sum(len(model.predict(str(p), conf=conf, imgsz=416, verbose=False)[0].boxes) > 0
                  for p in paths)
        print(f"conf {conf}: false alarm on {bad}/{len(paths)} empty images")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--out", required=True)
    c.add_argument("--count", type=int, default=150)
    c.add_argument("--camera", type=int, default=0)
    b = sub.add_parser("build")
    b.add_argument("--data", required=True)
    b.add_argument("--bg", required=True)
    k = sub.add_parser("check")
    k.add_argument("--model", required=True)
    k.add_argument("--bg", required=True)
    a = ap.parse_args()
    {"capture": capture, "build": build, "check": check}[a.cmd](a)


if __name__ == "__main__":
    main()