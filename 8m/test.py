import sys
import traceback

import torch
from ultralytics import YOLO

# ============================================================
# CONFIG
# ============================================================

# ONLY YOLOv8m
WEIGHTS = r"runs/detect/runs/detect/train_precision-2/weights/best.pt"

DATA = "Dataset/data.yaml"
SPLIT = "test"

# Base validation confidence
BASE_CONF = 0.50

# Application thresholds
THRESHOLDS = [0.70, 0.80]

# NMS IoU threshold
IOU_NMS = 0.25

# Output file
RESULTS = "validation_results.txt"

# ============================================================
# HELPERS
# ============================================================

def write_line(file_obj, text=""):
    print(text, flush=True)
    file_obj.write(text + "\n")


def get_class_index(names, target_name):
    """
    Return class index for a class name.
    """
    for idx, name in names.items():
        if target_name.lower() in name.lower():
            return idx

    return None


# ============================================================
# MAIN
# ============================================================

with open(RESULTS, "w") as f:

    try:

        # ------------------------------------------------
        # LOAD MODEL
        # ------------------------------------------------

        write_line(f, "=" * 90)
        write_line(f, "YOLOv8m VALIDATION RESULTS")
        write_line(f, "=" * 90)

        write_line(f, f"\nWeights: {WEIGHTS}")

        model = YOLO(WEIGHTS)

        names = model.names

        write_line(f, f"Classes: {names}")

        # =================================================
        # PRIORITY 1 — MODEL VALIDATION METRICS
        # =================================================

        write_line(f, "\n")
        write_line(f, "=" * 90)
        write_line(f, "PRIORITY 1 — MODEL VALIDATION METRICS")
        write_line(f, "=" * 90)

        metrics = model.val(
            data=DATA,
            split=SPLIT,
            conf=BASE_CONF,
            iou=IOU_NMS,
            verbose=False,
            plots=True,   # saves confusion matrix + PR curves
        )

        # ------------------------------------------------
        # CLASS INDICES
        # ------------------------------------------------

        barrier_i = get_class_index(names, "barrier")
        crack_i   = get_class_index(names, "crack")
        debris_i  = get_class_index(names, "debris")
        pothole_i = get_class_index(names, "pothole")

        # ------------------------------------------------
        # TABLE HEADER
        # ------------------------------------------------

        header = (
            f"{'Metric':<25}"
            f"{'Overall':<12}"
            f"{'Barrier':<12}"
            f"{'Crack':<12}"
            f"{'Debris':<12}"
            f"{'Pothole':<12}"
        )

        write_line(f, header)
        write_line(f, "-" * len(header))

        # ------------------------------------------------
        # mAP@0.50
        # ------------------------------------------------

        line = (
            f"{'mAP@0.50':<25}"
            f"{metrics.box.map50:<12.4f}"
            f"{metrics.box.ap50[barrier_i]:<12.4f}"
            f"{metrics.box.ap50[crack_i]:<12.4f}"
            f"{metrics.box.ap50[debris_i]:<12.4f}"
            f"{metrics.box.ap50[pothole_i]:<12.4f}"
        )

        write_line(f, line)

        # ------------------------------------------------
        # mAP@0.50-95
        # ------------------------------------------------

        line = (
            f"{'mAP@0.50-95':<25}"
            f"{metrics.box.map:<12.4f}"
            f"{metrics.box.ap[barrier_i]:<12.4f}"
            f"{metrics.box.ap[crack_i]:<12.4f}"
            f"{metrics.box.ap[debris_i]:<12.4f}"
            f"{metrics.box.ap[pothole_i]:<12.4f}"
        )

        write_line(f, line)

        # ------------------------------------------------
        # Precision
        # ------------------------------------------------

        line = (
            f"{'Precision(conf=0.50)':<25}"
            f"{metrics.box.mp:<12.4f}"
            f"{metrics.box.p[barrier_i]:<12.4f}"
            f"{metrics.box.p[crack_i]:<12.4f}"
            f"{metrics.box.p[debris_i]:<12.4f}"
            f"{metrics.box.p[pothole_i]:<12.4f}"
        )

        write_line(f, line)

        # ------------------------------------------------
        # Recall
        # ------------------------------------------------

        line = (
            f"{'Recall(conf=0.50)':<25}"
            f"{metrics.box.mr:<12.4f}"
            f"{metrics.box.r[barrier_i]:<12.4f}"
            f"{metrics.box.r[crack_i]:<12.4f}"
            f"{metrics.box.r[debris_i]:<12.4f}"
            f"{metrics.box.r[pothole_i]:<12.4f}"
        )

        write_line(f, line)

        # =================================================
        # PRIORITY 2 — APPLICATION THRESHOLD METRICS
        # =================================================

        write_line(f, "\n")
        write_line(f, "=" * 90)
        write_line(f, "PRIORITY 2 — APPLICATION THRESHOLD METRICS")
        write_line(f, "=" * 90)

        threshold_header = (
            f"{'Threshold':<12}"
            f"{'Overall P':<12}"
            f"{'Overall R':<12}"
            f"{'Pothole R':<12}"
            f"{'Crack R':<12}"
        )

        write_line(f, threshold_header)
        write_line(f, "-" * len(threshold_header))

        for conf in THRESHOLDS:

            threshold_metrics = model.val(
                data=DATA,
                split=SPLIT,
                conf=conf,
                iou=IOU_NMS,
                verbose=False,
            )

            overall_precision = float(threshold_metrics.box.mp)
            overall_recall    = float(threshold_metrics.box.mr)

            pothole_recall = float(
                threshold_metrics.box.r[pothole_i]
            )

            crack_recall = float(
                threshold_metrics.box.r[crack_i]
            )

            line = (
                f"{conf:<12.2f}"
                f"{overall_precision:<12.4f}"
                f"{overall_recall:<12.4f}"
                f"{pothole_recall:<12.4f}"
                f"{crack_recall:<12.4f}"
            )

            write_line(f, line)

    except Exception as e:

        write_line(
            f,
            f"\n[FAILED] {type(e).__name__}: {e}"
        )

        traceback.print_exc()

    finally:

        # Free GPU memory
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

# ============================================================
# DONE
# ============================================================

print("\nValidation complete.")
print(f"Results saved to: {RESULTS}")

sys.exit(0)
