# Bike-Path Hazard Detection

This program trains an AI model to spot hazards in photos of bike paths.
Show it enough labeled examples and it learns to find four things on its own
in new photos:

- **Barrier** – something blocking the path
- **Crack** – a crack in the pavement
- **Debris** – loose material or objects on the path
- **Pothole** – a hole in the pavement

## What's in this folder

| File | What it does |
|---|---|
| `train.py` | The main program — downloads the training photos, trains the model, then tests how good it turned out. |
| `train.sh` | Runs `train.py` on a shared computing cluster (SLURM) instead of your own laptop. |
| `test.py` | Re-checks an already-trained model and reports its accuracy. |
| `test.sh` | Runs `test.py` on the cluster. |
| `validation_results.txt` | The accuracy report from the last test run (see below). |
| `yolov8m.pt`, `yolo26n.pt` | Pretrained starting points the model builds on, so it isn't learning from zero. |
| `runs/` | Everything training and testing produce — the trained model files and result charts. |
| `train.out`, `train.err`, `val.out`, `val.err` | Log files from each run, useful for troubleshooting if something goes wrong. |

## How to run it

**1. Install the required software**
```bash
python -m venv venv && source venv/bin/activate
pip install ultralytics roboflow pyyaml torch
```

**2. Set your Roboflow key** — this lets the program download the training
photos. Get one from your Roboflow account.
```bash
export ROBOFLOW_API_KEY=your_api_key
```

**3. Train the model**
```bash
python train.py --model yolov8m.pt --epochs 200 --batch 16
```
On the cluster, use `sbatch train.sh` instead.

**4. Check how accurate it is**
```bash
python test.py
```

> ⚠️ **Security note:** [train.sh](train.sh) has a real API key typed
> directly into the file, which means anyone who sees it can use your
> Roboflow account. Generate a new key in Roboflow to replace it, and update
> the script to read the key from the environment (step 2 above) rather than
> hardcoding it.

## How good is the model right now?

Think of it in two numbers:
- **Precision** — when it flags a hazard, how often is it actually right?
- **Recall** — of all the real hazards in the photos, how many does it find?

Right now it's right **87% of the time** when it flags something, and it
catches **68% of the real hazards** overall. That performance isn't even
across hazard types, though:

| Hazard | Right when flagged | Real ones caught |
|---|---|---|
| Crack | 97% | 94% |
| Barrier | 92% | 75% |
| Pothole | 86% | 66% |
| Debris | 72% | 35% |

**Debris is the weak point** — the model misses most debris in the photos
and could use more training data or tuning. Cracks are its strongest skill.

You can also make the model more or less cautious depending on what matters
more for your use case:
- **More cautious** (only flag things it's 80%+ sure about): rarely wrong
  (97% right), but misses about half the real hazards.
- **Less cautious** (flag things it's 70%+ sure about): catches more
  hazards (60%), at the cost of being wrong a bit more often.
