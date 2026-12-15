"""Gradient clipping test on P2 (RNN and LSTM and GRU).

Run from the repository root: python experiments/clip_test.py
Outputs go to experiments/clip_test/, never to the main results.
"""

import csv
import os
import sys

sys.path.insert(0, os.getcwd())

from src import config
from src.train import train_experiment

CLIPS = {"1.0": 1.0, "5.0": 5.0, "none": float("inf")}
MODELS = ["rnn", "lstm", "gru"]
PERIOD = "P2"

rows = []
for name, clip in CLIPS.items():
    out_dir = os.path.join("experiments", "clip_test", f"clip_{name}")
    config.CLIP_NORM = clip
    config.CHECKPOINT_DIR = os.path.join(out_dir, "checkpoints")
    config.LOG_DIR = os.path.join(out_dir, "logs")

    for model in MODELS:
        train_experiment(model, PERIOD)
        log = os.path.join(config.LOG_DIR, f"{model}_{PERIOD}_training.csv")
        with open(log, encoding="utf-8") as f:
            data = list(csv.DictReader(f))
        best = max(data, key=lambda r: float(r["val_macro_f1"]))
        rows.append([model, PERIOD, name, best["epoch"],
                     round(float(best["val_macro_f1"]), 4)])

summary = os.path.join("experiments", "clip_test", "summary.csv")
with open(summary, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["model", "period", "clip_norm", "best_epoch", "val_macro_f1"])
    w.writerows(rows)

for r in rows:
    print(r)