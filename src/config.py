"""Shared settings for the whole project."""

import os
import torch

SEED = 42

# Data
RAW_FILE = "data/raw/Movies_and_TV.jsonl.gz"
PERIODS = {"P1": (2005, 2011), "P2": (2012, 2017), "P3": (2018, 2023)}
LABELS = {"negative": 0, "neutral": 1, "positive": 2}  # 1-2 / 3 / 4-5 stars
MIN_WORDS, MAX_WORDS = 5, 500
SPLIT = (0.70, 0.15, 0.15)

# Model
MAX_LEN = 256
EMBED_DIM = 128
HIDDEN_DIM = 128
NUM_CLASSES = 3
DROPOUT = 0.3
MODEL_TYPES = ["rnn", "lstm", "gru"]

# Training
BATCH_SIZE = 64
LR = 1e-3
EPOCHS = 8
CLIP_NORM = 1.0

# Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Two dataset sizes are compared in this project. Every stage reads the
# data and writes its outputs according to the active dataset:
#   small: 500 reviews per class per period    (1,500 per period)
#   large: 15,000 reviews per class per period (45,000 per period)
# Select one with --data small|large (python -m src.main / src.demo / src.prepare_data).
DATASETS = {
    "small": {
        "per_class": 500,
        "pool_size": 3000,  # reservoir candidates kept per (period, label) group
        "processed_dir": "data/processed_small",
        "results_dir": "results",
        "checkpoint_dir": "checkpoints",
        "log_dir": "logs",
    },
    "large": {
        "per_class": 15000,
        "pool_size": 30000,
        "processed_dir": "data/processed",
        "results_dir": "results_more_data",
        "checkpoint_dir": "checkpoints_more_data",
        "log_dir": "results_more_data/logs",
    },
}
DEFAULT_DATASET = "large"


def set_dataset(name):
    """Point all data / output paths to the chosen dataset size."""
    global DATASET, PER_CLASS, POOL_SIZE, PROCESSED_DIR, RESULTS_DIR
    global CHECKPOINT_DIR, LOG_DIR, MACRO_F1_DIR, TEMPORAL_DROP_DIR
    global RETRAINING_GAP_DIR, CLASS_METRICS_DIR, CONFUSION_DIR
    global PREDICTIONS_DIR, PROBABILITY_DIR, FIGURE_DIR, DEMO_DIR

    d = DATASETS[name]
    DATASET = name
    PER_CLASS = d["per_class"]
    POOL_SIZE = d["pool_size"]
    PROCESSED_DIR = d["processed_dir"]
    RESULTS_DIR = d["results_dir"]
    CHECKPOINT_DIR = d["checkpoint_dir"]
    LOG_DIR = d["log_dir"]

    MACRO_F1_DIR = os.path.join(RESULTS_DIR, "macro_f1")
    TEMPORAL_DROP_DIR = os.path.join(RESULTS_DIR, "temporal_drop")
    RETRAINING_GAP_DIR = os.path.join(RESULTS_DIR, "retraining_gap")
    CLASS_METRICS_DIR = os.path.join(RESULTS_DIR, "class_metrics")
    CONFUSION_DIR = os.path.join(RESULTS_DIR, "confusion_matrices")
    PREDICTIONS_DIR = os.path.join(RESULTS_DIR, "predictions")
    PROBABILITY_DIR = os.path.join(RESULTS_DIR, "probability")
    FIGURE_DIR = os.path.join(RESULTS_DIR, "figures")
    DEMO_DIR = os.path.join(RESULTS_DIR, "demo")

    for directory in [
        RESULTS_DIR, MACRO_F1_DIR, TEMPORAL_DROP_DIR, RETRAINING_GAP_DIR,
        CLASS_METRICS_DIR, CONFUSION_DIR, PREDICTIONS_DIR, PROBABILITY_DIR,
        FIGURE_DIR, DEMO_DIR, CHECKPOINT_DIR, LOG_DIR,
    ]:
        os.makedirs(directory, exist_ok=True)


set_dataset(DEFAULT_DATASET)
