#!/usr/bin/env python3
"""YOLOv11 training pipeline — precision-tuned for the 4-class
Roboflow "objects-on-bike-paths" dataset (Barrier / Crack / Debris / Pothole).

Key precision-oriented changes vs. the original script:
  * Correct nc=4 + real class names (was nc=7).
  * flipud disabled (vertical flips are nonsensical for road imagery).
  * close_mosaic in final epochs (large precision gain on small datasets).
  * Cosine LR, warmup, lower lr0, stronger weight decay.
  * Reasonable batch (32) instead of 128 on a small dataset.
  * Post-training conf-threshold sweep that reports the threshold
    maximising precision subject to a minimum recall floor.
  * Removed the broken sweep (it overwrote runs and never returned best).

Usage:
    export ROBOFLOW_API_KEY=your_api_key
    python train.py --model yolo11s.pt --epochs 200 --batch 32 --export-tflite
"""

import argparse
import json
import os
import csv
from pathlib import Path
from typing import Dict, Optional, List
from datetime import datetime

try:
    import torch
except ImportError:
    torch = None

# Anchor working directory to this script's location so relative paths
# (dataset download, runs/) are correct even when the SLURM cd fails.
os.chdir(Path(__file__).resolve().parent)

try:
    from roboflow import Roboflow
except ImportError:
    print("roboflow not installed. Run: pip install roboflow")
    Roboflow = None

try:
    from ultralytics import YOLO
except ImportError:
    print("ultralytics not installed. Run: pip install ultralytics")
    YOLO = None

try:
    import yaml
except ImportError:
    print("pyyaml not installed. Run: pip install pyyaml")
    yaml = None


# ---- Dataset constants ------------------------------------------------------
# Match the Roboflow project shown in the dataset preview.
CLASS_NAMES: List[str] = ["Barrier", "Crack", "Debris", "Pothole"]
NUM_CLASSES: int = len(CLASS_NAMES)


def ts() -> str:
    return datetime.now().isoformat(timespec="seconds")


def download_dataset(
    api_key: str,
    project: str = "bike-path-objects",
    version: int = 2,
    output_dir: str = "Dataset",
) -> Path:
    """Download dataset from Roboflow in YOLO format."""
    if Roboflow is None:
        raise RuntimeError("roboflow package required. Install: pip install roboflow")
    print(f"[{ts()}] Downloading {project} v{version} from Roboflow...")
    rf = Roboflow(api_key=api_key)
    project_obj = rf.project(project)
    dataset = project_obj.version(version).download("yolov8", location=output_dir)

    dataset_path = Path(dataset.location)
    print(f"[{ts()}] Dataset downloaded to: {dataset_path}")
    return dataset_path


def prepare_data_yaml(dataset_path: Path) -> Path:
    """Ensure data.yaml exists with the correct class count and names.

    Roboflow ships its own data.yaml. We trust it if it exists AND has the
    expected number of classes; otherwise we rewrite it. The original script
    was hardcoded to nc=7 with placeholder names, which silently corrupted
    training on this 4-class dataset.
    """
    if yaml is None:
        raise RuntimeError("pyyaml package required. Install: pip install pyyaml")

    data_yaml_path = dataset_path / "data.yaml"

    # If Roboflow's data.yaml is correct, keep it.
    if data_yaml_path.exists():
        try:
            with open(data_yaml_path, "r") as f:
                existing = yaml.safe_load(f) or {}
            if existing.get("nc") == NUM_CLASSES:
                print(f"[{ts()}] Using existing data.yaml at {data_yaml_path} "
                      f"(nc={NUM_CLASSES} ✓)")
                return data_yaml_path
            print(f"[{ts()}] Existing data.yaml has nc={existing.get('nc')} "
                  f"(expected {NUM_CLASSES}). Rewriting.")
        except Exception as e:
            print(f"[{ts()}] Could not parse existing data.yaml ({e}). Rewriting.")

    train_dir = dataset_path / "train" / "images"
    val_dir = dataset_path / "valid" / "images"
    test_dir = dataset_path / "test" / "images"

    data_config = {
        "path": str(dataset_path),
        "train": str(train_dir.relative_to(dataset_path)),
        "val": str(val_dir.relative_to(dataset_path)),
        "nc": NUM_CLASSES,
        "names": CLASS_NAMES,
    }
    if test_dir.exists():
        data_config["test"] = str(test_dir.relative_to(dataset_path))

    with open(data_yaml_path, "w") as f:
        yaml.dump(data_config, f, default_flow_style=False, sort_keys=False)

    print(f"[{ts()}] Wrote data.yaml at {data_yaml_path} (nc={NUM_CLASSES})")
    return data_yaml_path


def train_model(
    data_yaml: Path,
    model: str = "yolov8m.pt",           # 's' is good for mobile; consider 'n' if FPS suffers
    epochs: int = 200,                    # cracks need longer convergence
    imgsz: int = 640,                     # CRITICAL: increase from 640 — cracks are thin
    batch_size: int = 16,                 # L4 has 24 GB VRAM; 16 at 640px fits with exclusive GPU access
    lr0: float = 0.001,                    # standard SGD start works well for fine-tuning
    lrf: float = 0.01,                    # final lr = lr0 * lrf
    momentum: float = 0.937,
    weight_decay: float = 0.0005,         # YOLO default; your 0.001 risks underfitting minority classes

    # --- augmentation (tuned for road surface hazards) ---
    hsv_h: float = 0.015,                 # keep — small hue shift
    hsv_s: float = 0.45,                   # asphalt color matters; moderate saturation jitter
    hsv_v: float = 0.45,                   # INCREASE — sun/shadow on bike paths varies a lot
    degrees: float = 6.0,                 # bike lean introduces real rotation
    translate: float = 0.10,              # hazards appear anywhere in frame
    scale: float = 0.45,                   # distance to hazard varies (approaching pothole)
    shear: float = 1.0,                   # mild perspective from handlebar mount
    perspective: float = 0.0000,          # small perspective — helps with viewpoint variation
    flipud: float = 0.0,                  # KEEP OFF — gravity-aligned, correct
    fliplr: float = 0.5,                  # keep — symmetric
    mosaic: float = 0.3,
    mixup: float = 0.01,                   # SMALL amount helps with class imbalance
    copy_paste: float = 0.02,              # ENABLE — great for boosting minority classes (debris, barriers)
    close_mosaic: int = 50,               # keep — clean final epochs

    # --- schedule ---
    cos_lr: bool = True,
    warmup_epochs: float = 3.0,           # 5 is too long; 3 is standard
    warmup_momentum: float = 0.8,
    warmup_bias_lr: float = 0.1,
    patience: int = 30,                   # INCREASE — cracks plateau then improve
    project: str = "runs/detect",
    name: str = "train",
    single_cls: bool = False,
    export_tflite: bool = False,          # exported separately after conf tuning

    # --- loss weights (add these — not in original) ---
    box: float = 7.5,                     # default; bounding box loss
    cls: float = 0.6,                     # default
    dfl: float = 1.5,                     # default

    # --- additional recommended ---
    rect: bool = False,                   # keep False with mosaic
    multi_scale: bool = False,            # off — saves memory, still gets scale aug via `scale`
    optimizer: str = "AdamW",
    amp: bool = True,                     # mixed precision — faster + less VRAM
    cache: str = "disk",                  # 9k images: disk cache cuts epoch I/O dramatically
    workers: int = 8,                     # L4 nodes: 128 logical CPUs / 8 GPUs = 16 CPUs/job; 8 is safe
    ) -> Dict:
    """Train YOLOv11 with precision-focused hyperparameters."""
    if YOLO is None:
        raise RuntimeError("ultralytics package required. Install: pip install ultralytics")

    if torch is not None and torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info(0)
        free_gb, total_gb = free / 1024**3, total / 1024**3
        print(f"[{ts()}] GPU 0: {free_gb:.1f} GB free / {total_gb:.1f} GB total")
        if free_gb < 2.0:
            raise RuntimeError(
                f"GPU 0 has only {free_gb:.1f} GB free ({total_gb:.1f} GB total). "
                "Another job is likely sharing your GPU. "
                "Ensure your SLURM script has '#SBATCH --gres=gpu:1' and resubmit."
            )
        torch.cuda.empty_cache()

    print(f"[{ts()}] Starting YOLOv11 training...")
    print(f"  Model: {model}")
    print(f"  Data: {data_yaml}")
    print(f"  Epochs: {epochs}  | patience={patience} | close_mosaic={close_mosaic}")
    print(f"  Batch size: {batch_size} | imgsz: {imgsz}")
    print(f"  lr0={lr0} lrf={lrf} cos_lr={cos_lr} weight_decay={weight_decay}")
    print(f"  flipud={flipud} fliplr={fliplr} mosaic={mosaic} mixup={mixup}")

    model_obj = YOLO(model)

    results = model_obj.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch_size,
        lr0=lr0,
        lrf=lrf,
        momentum=momentum,
        weight_decay=weight_decay,
        warmup_epochs=warmup_epochs,
        warmup_momentum=warmup_momentum,
        warmup_bias_lr=warmup_bias_lr,
        cos_lr=cos_lr,
        optimizer=optimizer,
        amp=amp,
        cache=cache,
        workers=workers,
        hsv_h=hsv_h,
        hsv_s=hsv_s,
        hsv_v=hsv_v,
        degrees=degrees,
        translate=translate,
        scale=scale,
        shear=shear,
        perspective=perspective,
        flipud=flipud,
        fliplr=fliplr,
        mosaic=mosaic,
        mixup=mixup,
        copy_paste=copy_paste,
        close_mosaic=close_mosaic,
        single_cls=single_cls,
        project=project,
        name=name,
        patience=patience,
        device=0,
        verbose=True,
        cls=0.7,
        box=7.5,
        dfl=1.5,
    )

    results_dir = Path(project) / name
    print(f"[{ts()}] Training complete. Results -> {results_dir}")

    return {
        "results_dir": str(results_dir),
        "timestamp": ts(),
        "model": model,
        "epochs": epochs,
        "batch_size": batch_size,
        "best_weights": str(results_dir / "weights" / "best.pt"),
    }


def find_best_conf_threshold(
    best_weights: Path,
    data_yaml: Path,
    imgsz: int = 640,
    min_recall: float = 0.60,
    conf_grid: Optional[List[float]] = None,
) -> Dict:
    """Sweep confidence thresholds on val set to find the one maximising
    precision subject to a recall floor. This is where the bulk of the
    "precision over 60%" gain typically comes from once the model is trained.
    """
    if YOLO is None:
        raise RuntimeError("ultralytics package required.")
    if conf_grid is None:
        conf_grid = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35,
                     0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]

    model = YOLO(str(best_weights))
    sweep = []
    print(f"\n[{ts()}] Sweeping confidence thresholds on validation set...")
    print(f"  recall floor: {min_recall:.2f}")

    for conf in conf_grid:
        metrics = model.val(
            data=str(data_yaml),
            imgsz=imgsz,
            conf=conf,
            iou=0.6,
            device=0,
            verbose=False,
            plots=False,
        )
        # ultralytics 8+: metrics.box.mp / .mr / .map50 / .map
        precision = float(getattr(metrics.box, "mp", 0.0))
        recall = float(getattr(metrics.box, "mr", 0.0))
        map50 = float(getattr(metrics.box, "map50", 0.0))
        map5095 = float(getattr(metrics.box, "map", 0.0))
        sweep.append({
            "conf": conf,
            "precision": precision,
            "recall": recall,
            "mAP50": map50,
            "mAP50-95": map5095,
        })
        print(f"  conf={conf:.2f}  P={precision:.3f}  R={recall:.3f}  "
              f"mAP50={map50:.3f}  mAP50-95={map5095:.3f}")

    # Pick the threshold maximising precision while keeping recall >= floor.
    eligible = [s for s in sweep if s["recall"] >= min_recall]
    if eligible:
        best = max(eligible, key=lambda s: s["precision"])
        chosen_reason = f"max precision with recall >= {min_recall}"
    else:
        # Recall floor unmet — fall back to best F1-ish trade-off.
        def f1(s):
            p, r = s["precision"], s["recall"]
            return 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        best = max(sweep, key=f1)
        chosen_reason = "recall floor unmet; picked best F1 instead"

    print(f"\n[{ts()}] Best conf threshold: {best['conf']:.2f}  "
          f"(P={best['precision']:.3f}  R={best['recall']:.3f})  -- {chosen_reason}")
    return {"sweep": sweep, "best": best, "reason": chosen_reason}


def save_metrics(results_dir: Path, metrics_data: Dict) -> None:
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    json_path = results_dir / "metrics.json"
    with open(json_path, "w") as f:
        json.dump(metrics_data, f, indent=2)
    print(f"[{ts()}] Metrics JSON -> {json_path}")

    # Flat CSV for the top-level scalar fields only.
    csv_path = results_dir / "metrics.csv"
    flat = {k: v for k, v in metrics_data.items()
            if not isinstance(v, (dict, list))}
    if flat:
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=flat.keys())
            writer.writeheader()
            writer.writerow(flat)
        print(f"[{ts()}] Metrics CSV  -> {csv_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Train YOLOv8 on the 4-class bike-path dataset (precision-tuned)."
    )
    parser.add_argument("--api-key", default=os.environ.get("ROBOFLOW_API_KEY"),
                        help="Roboflow API key (env: ROBOFLOW_API_KEY)")
    parser.add_argument("--project", default="bike-path-objects",
                        help="Roboflow project name")
    parser.add_argument("--version", type=int, default=2,
                        help="Roboflow dataset version")
    parser.add_argument("--model", default="yolov8m.pt",
                        choices=["yolov8n.pt", "yolov8s.pt", "yolov8m.pt",
                                 "yolov8l.pt", "yolov8x.pt"],
                        help="YOLOv11 size. 's' is the recommended starting "
                             "point for ~2k-instance datasets.")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch", type=int, default=16,
                        help="Batch size. Use -1 for YOLO auto-sizing. 16 fits L4 24GB at 640px "
                             "when you have exclusive GPU access (--gres=gpu:1 in SLURM).")
    parser.add_argument("--workers", type=int, default=8,
                        help="Dataloader workers. AAU AI-Lab L4 nodes have 128 logical CPUs; "
                             "8 workers per GPU job is safe.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--lr", type=float, default=0.001,
                        help="Initial LR (lower than YOLO default 0.01 — better precision).")
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--close-mosaic", type=int, default=30,
                        help="Disable mosaic for the last N epochs.")
    parser.add_argument("--single-cls", action="store_true",
                        help="Treat all classes as one (debug/upper-bound check).")
    parser.add_argument("--no-tune-conf", action="store_true",
                        help="Skip the post-training confidence threshold sweep.")
    parser.add_argument("--min-recall", type=float, default=0.60,
                        help="Recall floor for conf-threshold selection.")
    parser.add_argument("--export-tflite", action="store_true")
    parser.add_argument("--output", default="runs/detect")
    parser.add_argument("--name", default="train")

    args = parser.parse_args()

    if not args.api_key:
        raise ValueError("Roboflow API key required. Set ROBOFLOW_API_KEY or use --api-key.")

    print(f"[{ts()}] ========== YOLOv11 Training Start ==========")

    # 1. Download
    dataset_path = download_dataset(api_key=args.api_key,
                                    project=args.project,
                                    version=args.version)

    # 2. Prepare data.yaml (nc=4, real class names)
    data_yaml = prepare_data_yaml(dataset_path)

    # 3. Train
    print(f"\n[{ts()}] ========== Training ==========")
    train_results = train_model(
        data_yaml=data_yaml,
        model=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch_size=args.batch,
        lr0=args.lr,
        patience=args.patience,
        close_mosaic=args.close_mosaic,
        single_cls=args.single_cls,
        project=args.output,
        name=args.name,
        workers=args.workers,
        export_tflite=False,  # we export AFTER conf tuning
    )
    results_dir = Path(train_results["results_dir"])
    best_weights = Path(train_results["best_weights"])

    # 4. Conf-threshold sweep (the actual precision lever at inference time)
    sweep_data = None
    if not args.no_tune_conf and best_weights.exists():
        sweep_data = find_best_conf_threshold(
            best_weights=best_weights,
            data_yaml=data_yaml,
            imgsz=args.imgsz,
            min_recall=args.min_recall,
        )

    # 5. Optional TFLite export from the best weights
    if args.export_tflite and best_weights.exists():
        print(f"\n[{ts()}] Exporting best.pt to TFLite...")
        best_model = YOLO(str(best_weights))
        tflite_path = best_model.export(format="tflite", imgsz=args.imgsz)
        print(f"[{ts()}] TFLite -> {tflite_path}")

    # 6. Save metrics
    metrics = {
        "timestamp": train_results["timestamp"],
        "model": train_results["model"],
        "epochs": train_results["epochs"],
        "batch_size": train_results["batch_size"],
        "learning_rate": args.lr,
        "image_size": args.imgsz,
        "dataset": args.project,
        "dataset_version": args.version,
        "num_classes": NUM_CLASSES,
        "class_names": CLASS_NAMES,
        "single_cls": args.single_cls,
    }
    if sweep_data is not None:
        metrics["conf_sweep"] = sweep_data["sweep"]
        metrics["best_conf"] = sweep_data["best"]["conf"]
        metrics["best_precision"] = sweep_data["best"]["precision"]
        metrics["best_recall"] = sweep_data["best"]["recall"]
        metrics["best_mAP50"] = sweep_data["best"]["mAP50"]

    save_metrics(results_dir, metrics)

    print(f"\n[{ts()}] ========== Done ==========")
    print(f"Results: {results_dir}")
    if sweep_data is not None:
        b = sweep_data["best"]
        print(f"Use conf={b['conf']:.2f} at inference for "
              f"P={b['precision']:.3f} R={b['recall']:.3f}")


if __name__ == "__main__":
    main()
