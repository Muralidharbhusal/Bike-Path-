#!/bin/bash
#SBATCH --job-name=val_tiers     # Job name
#SBATCH --output=val.out         # Standard output log
#SBATCH --error=val.err          # Standard error log
#SBATCH --gres=gpu:1             # 1 GPU
#SBATCH --cpus-per-task=8        # val is light; 8 cores is plenty
#SBATCH --mem=16G                # 16 GB ample for batch=16 @ 640
#SBATCH --time=00:30:00          # Two val runs finish in minutes

# Activate Python virtual environment
source ~/venvs/yolo/bin/activate

# Project directory (same as training)
cd ~/S10/tiled/tiled1/tiled+org/8m

# Run YOLOv8 validation at the two application confidence thresholds:
#   * conf=0.70 -> alert tier (recall matters)
#   * conf=0.80 -> log/municipality tier (precision matters)
# Prints a table with Overall P, Overall R, Pothole R, Crack R for each
# threshold -- copy these into the report table.
python test.py

