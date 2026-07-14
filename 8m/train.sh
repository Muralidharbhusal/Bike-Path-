#!/bin/bash
#SBATCH --job-name=4_Tiled         # Job name
#SBATCH --output=train.out       # Standard output log
#SBATCH --error=train.err        # Standard error log
#SBATCH --gres=gpu:1             # Request 1 GPU
#SBATCH --cpus-per-task=15       # Number of CPU cores
#SBATCH --mem=24G                # Memory
#SBATCH --time=12:00:00          # Maximum runtime (HH:MM:SS)
 
# Roboflow credentials — set this in your shell/SLURM environment before
# submitting, e.g.: export ROBOFLOW_API_KEY=your_api_key
: "${ROBOFLOW_API_KEY:?ROBOFLOW_API_KEY is not set}"
 
# Activate Python virtual environment
source ~/venvs/yolo/bin/activate
 
# Project directory
cd ~/S10/tiled/tiled1/tiled+org/8m
 
# Precision-tuned run.
#  d * yolo11s instead of yolo11n -> better feature capacity for 4 visually
#     similar damage classes (the precision difference is usually large
#     between n and s on small datasets).
#   * batch 32 instead of 128 -> more updates per epoch on ~2k instances.
#   * 200 epochs with patience 30 + close_mosaic 20 -> the model gets a
#     "clean" final phase with no mosaic, which is the standard precision
#     boost trick.
#   * After training, the script sweeps confidence thresholds on the
#     validation set and prints the threshold that maximises precision
#     while keeping recall >= 0.40. Use that threshold at inference.
python train.py \
    --model yolov8m.pt \
    --epochs 200 \
    --batch 16\
    --imgsz 640 \
    --export-tflite \
    --output runs/detect \
    --name train_precision
 
# If yolo11s still doesn't clear 60% precision, try the medium model:
# python train.py --model yolo11m.pt --epochs 200 --batch 16 --lr 0.004 \
#     --patience 30 --close-mosaic 20 --export-tflite \
#     --output runs/v11/detect --name train_m_precision


