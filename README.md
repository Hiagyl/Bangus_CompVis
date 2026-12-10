# Bangus X-Ray Mirror (Python + OpenCV)

Live camera -> finds the bangus -> bends an anatomy model to its body -> X-ray overlay
with a control panel, measurements and 13 toggleable layers.
The fish is found by a trained YOLO11 segmentation model (a colour-threshold fallback is kept as baseline B0).
The anatomy is an illustration, not a scan.

## Setup (VS Code terminal)
    python -m venv .venv
    .venv\Scripts\activate          (Windows)   |   source .venv/bin/activate   (Mac/Linux)
    pip install -r requirements.txt

## Run
    python bangus_xray.py --model weights/bangus_seg_v1.pt    # webcam 0, trained detector
    python bangus_xray.py                   # webcam 0, colour baseline (B0)
    python bangus_xray.py --camera 1        # another camera
    python bangus_xray.py --video fish.mp4  # recorded clip
    python bangus_xray.py --demo            # fake fish, no camera
    python bangus_xray.py --width 640       # faster on slow laptops
    python bangus_xray.py --px-per-cm 12    # real sizes (see below)

## Detector
With `--model` the fish is found by a YOLO11n-seg model, so shadows and other objects are ignored and
TRACK % is the model's confidence. Without it the old colour method is used (baseline B0, for the ablation).

    python bangus_xray.py --model weights/bangus_seg_v1.pt --conf 0.5 --imgsz 640 --device cpu

### Training data
- Non-Dagupan-Bangus, Roboflow Universe (workspace `nondagupan-bangus`, v1), one class, polygon masks. Licence: see the dataset page; credit the authors.
- The dataset is not stored in this repo (`datasets/` is git-ignored). Download it from Roboflow in YOLO segmentation format.

### Train
    python train_detector.py --data path/to/data.yaml --base yolo11n-seg.pt --epochs 100 --imgsz 640
Training was done in Google Colab on a T4 (about 9 min). Curves are in `results/bangus_v1/`.

### Results and a warning
| Split | Images | Mask mAP50 | Mask mAP50-95 |
|---|---|---|---|
| valid | 71 | 1.00 | 0.994 |
| test | 35 | 1.00 | 0.997 |

These scores are inflated: the valid and test splits contain near-copies of the training photos
(augmented versions of the same few fish). They show the pipeline works, not how it handles a new fish.
The real evaluation uses our own photos of different fish (TODO: add the table here).

## Repo layout
    bangus_xray.py       live mirror
    train_detector.py    detector training + evaluation
    data/bangus.yaml     example dataset config
    weights/             trained weights (bangus_seg_v1.pt)
    results/             training curves and metrics

## Licence note
Ultralytics YOLO is AGPL-3.0. Check this fits your use before distributing.

## Layers (click them in the side panel, or press the key)
1 Skull & jaw | 2 Backbone | 3 Ribs | 4 Fine bones (tinik) | 5 Fins | 6 Muscle
7 Liver & gut | 8 Swim bladder | 9 Heart & gills | 0 Blood flow (moving cells)
N Brain & nerves | G Gonad & kidney | K Scales | A all on/off

## Other keys
T labels | Z scanner sweep | L film/blue look | F flip head/tail | V flip belly/back
B calibrate empty background (remove fish first) | R reset | H hide HUD | P pause | C save | Q quit
Sliders: Sensitivity, Darken, X-ray strength.

## Real sizes in cm
Put a ruler flat next to the fish, run once, and measure how many pixels 1 cm covers
in the picture (at the --width you use, default 960). Then run with --px-per-cm <that number>.
Without it, measurements show in pixels.

## Best results
One whole bangus, side-on, on a plain dark cloth, even light, camera fixed above it, fish not touching the frame edge.
If the overlay catches shadows: raise Sensitivity, or press B with the fish removed, then put it back.

## Where to extend
Landmarks -> replace the PCA axis and the F/V flip keys with a 12-point keypoint model
Layer functions (skull(), gut(), ...) -> replace the drawn shapes with ones traced from a real X-ray or dissection photo