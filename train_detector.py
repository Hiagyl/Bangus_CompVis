"""Train the bangus segmentation model used by bangus_xray.py --model.

1. Label your photos with masks (CVAT, Label Studio or Roboflow) and export in
   "YOLO segmentation" format. One class: bangus.
2. Split by FISH, not by image: all photos of one fish go in the same split.
   Otherwise the test score is inflated.
3. Point --data at the dataset yaml (see data/bangus.yaml) and run:

    python train_detector.py --data data/bangus.yaml
    python train_detector.py --data data/bangus.yaml --base yolo11s-seg.pt --epochs 150

The best weights end up in runs/segment/<name>/weights/best.pt. Use them with:

    python bangus_xray.py --model runs/segment/bangus/weights/best.pt

Needs: pip install ultralytics
"""
import argparse

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dataset yaml in YOLO segmentation format")
    ap.add_argument("--base", default="yolo11n-seg.pt",
                    help="pretrained start (n = fastest, s = more accurate)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--name", default="bangus")
    ap.add_argument("--seed", type=int, default=0, help="use 3 seeds and report mean and sd")
    ap.add_argument("--device", help="cpu, 0, mps")
    args = ap.parse_args()

    model = YOLO(args.base)
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                name=args.name, seed=args.seed, device=args.device,
                # light-and-glare robustness, flip is safe for a one-class fish detector
                hsv_h=.02, hsv_s=.6, hsv_v=.5, fliplr=.5, degrees=15, mosaic=1.0,
                patience=30)

    # numbers for the paper: mask and box mAP on the held-out split
    m = model.val(data=args.data, split="test" if _has_test(args.data) else "val")
    print(f"mask mAP50 {m.seg.map50:.3f}  mAP50-95 {m.seg.map:.3f}  "
          f"box mAP50 {m.box.map50:.3f}")


def _has_test(yaml_path):
    import yaml
    with open(yaml_path) as f:
        return bool(yaml.safe_load(f).get("test"))


if __name__ == "__main__":
    main()