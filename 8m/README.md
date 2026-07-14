# Bike-Path Hazard Detection

YOLOv8 object detector for road-surface hazards in bike-path imagery, fine-tuned
on a 4-class Roboflow dataset (`bike-path-objects`, v2):

| Class | Description |
|---|---|
| `Barrier` | Physical obstruction blocking the path |
| `Crack` | Pavement cracking |
| `Debris` | Loose material/objects on the riding surface |
| `Pothole` | Surface cavity/pothole |

Base model: `yolov8m.pt` (Ultralytics YOLOv8, medium). Training is
precision-oriented — tuned for a small (~9k image), class-imbalanced,
visually-similar-class dataset where false positives are more costly than
missed detections.

## Repository layout

| Path | Description |
|---|---|
| `train.py` | Pipeline entry point: pulls the dataset from Roboflow, validates/regenerates `data.yaml` (`nc=4`, correct class names), runs `model.train()`, sweeps confidence thresholds post-training, optionally exports to TFLite, and serializes run metrics to `metrics.json`/`metrics.csv`. |
| `train.sh` | SLURM job spec (`--gres=gpu:1`, 15 CPUs, 24 GB RAM, 12h wall clock) invoking `train.py` with the production hyperparameters (`yolov8m.pt`, 200 epochs, batch 16, imgsz 640). |
| `test.py` | Standalone evaluation script — loads `best.pt`, runs `model.val()` on the `test` split at `conf=0.50` for headline metrics (mAP@0.50, mAP@0.50-95, P/R per class), then re-runs at `conf∈{0.70, 0.80}` to report deployment-tier P/R. Writes `validation_results.txt`. |
| `test.sh` | SLURM job spec for `test.py` (1 GPU, 8 CPUs, 16 GB, 30 min). |
| `validation_results.txt` | Latest evaluation output (see [Results](#results)). |
| `yolov8m.pt` | Pretrained COCO checkpoint used as the fine-tuning base. |
| `yolo26n.pt` | Alternate/nano checkpoint. |
| `runs/detect/` | Ultralytics run artifacts: `weights/{best,last}.pt`, `results.csv`, PR/F1/P/R curves, confusion matrices, batch mosaics, `args.yaml` (full resolved hyperparameter set per run). |
| `train.out`/`.err`, `val.out`/`.err` | Captured stdout/stderr from the SLURM jobs. |

## Training configuration

Key deviations from Ultralytics defaults, set in `train_model()`
([train.py](train.py)):

- **Optimizer/schedule**: AdamW, `lr0=0.001`, `lrf=0.01`, cosine LR
  (`cos_lr=True`), 3-epoch warmup, `weight_decay=5e-4`.
- **Loss weights**: `box=7.5`, `cls=0.6` (0.7 passed at call site — see note
  below), `dfl=1.5`.
- **Augmentation**: `hsv_v=0.45` (bike-path imagery has high sun/shadow
  variance), `degrees=6.0` + `shear=1.0` (camera-mount tilt), `scale=0.45`,
  `flipud=0.0` (vertical flips are physically invalid for gravity-aligned
  road hazards), `fliplr=0.5`, `mosaic=0.3`, `mixup=0.01`, `copy_paste=0.02`
  (boosts minority classes — Debris, Barrier), `close_mosaic=50` (mosaic
  disabled for the final 50 epochs to sharpen small/thin features like
  cracks).
- **Runtime**: `imgsz=640`, `batch=16`, AMP enabled, `cache=disk`,
  `workers=8`, `patience=30`.
- **Post-training confidence sweep**: `find_best_conf_threshold()` evaluates
  `conf ∈ [0.10, 0.70]` (step 0.05) on the val split and selects the
  threshold that maximizes precision subject to `recall >= min_recall`
  (default 0.60), falling back to best F1 if the floor isn't met. NMS
  `iou=0.6` during the sweep.

> Note: `cls`/`box`/`dfl` are passed twice in [train.py](train.py) —
> once as function parameters and again as literals in the `model.train()`
> call (`cls=0.7, box=7.5, dfl=1.5`), which silently overrides the
> parameterized `cls=0.6`. Worth cleaning up if you need `cls` to be
> configurable.

## Setup

```bash
python -m venv venv && source venv/bin/activate
pip install ultralytics roboflow pyyaml torch
```

Requires a Roboflow API key scoped to the `bike-path-objects` project:

```bash
export ROBOFLOW_API_KEY=your_api_key
```

## Usage

Local training run:

```bash
python train.py \
    --model yolov8m.pt \
    --epochs 200 \
    --batch 16 \
    --imgsz 640 \
    --export-tflite \
    --output runs/detect \
    --name train_precision
```

SLURM:

```bash
sbatch train.sh
```

Relevant CLI flags (`train.py --help`): `--lr`, `--patience`,
`--close-mosaic`, `--single-cls` (collapse to binary detection as a debug
upper bound), `--min-recall` (recall floor for the conf sweep),
`--no-tune-conf` (skip the sweep), `--export-tflite`.

Evaluation:

```bash
python test.py       # or: sbatch test.sh
```

`WEIGHTS` in [test.py](test.py) is hardcoded to
`runs/detect/runs/detect/train_precision-2/weights/best.pt` — update it to
point at whichever run you want to score. `IOU_NMS=0.25` and
`BASE_CONF=0.50` are also hardcoded at the top of the file.


## Results

Latest run — `train_precision-2` (YOLOv8m, 200 epochs), test split, `IoU_NMS=0.25`:

**Headline metrics (`conf=0.50`):**

| Metric | Overall | Barrier | Crack | Debris | Pothole |
|---|---|---|---|---|---|
| mAP@0.50 | 0.656 | 0.740 | 0.941 | 0.306 | 0.635 |
| mAP@0.50-95 | 0.460 | 0.543 | 0.735 | 0.186 | 0.376 |
| Precision | 0.865 | 0.919 | 0.966 | 0.715 | 0.860 |
| Recall | 0.675 | 0.749 | 0.942 | 0.348 | 0.659 |

**Deployment-tier sweep:**

| Conf threshold | Overall P | Overall R | Pothole R | Crack R |
|---|---|---|---|---|
| 0.70 (alert tier) | 0.925 | 0.605 | 0.591 | 0.917 |
| 0.80 (log/municipality tier) | 0.970 | 0.497 | 0.488 | 0.758 |

**Analysis:** Crack is the best-performing class across all metrics
(mAP@0.50-95 = 0.735), consistent with it being the highest-instance-count
class. Debris is the clear bottleneck — recall of 0.348 at `conf=0.50`
indicates the model misses the majority of debris instances, likely driven
by class imbalance and high intra-class visual variance (debris covers a
broad range of object appearances vs. the more geometrically consistent
Crack/Pothole/Barrier classes). At the `conf=0.80` deployment tier, overall
recall drops to ~0.50 — acceptable for a low-false-positive municipal
logging use case, but insufficient if the alert tier requires catching most
real hazards; `conf=0.70` is the better operating point for recall-sensitive
deployments (crack recall 0.917 vs. 0.758 at 0.80).
