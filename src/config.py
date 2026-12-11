"""Shared settings for the whole project."""

import os
import torch

SEED = 42

# Data
RAW_FILE = "data/raw/Movies_and_TV.jsonl.gz"
PROCESSED_DIR = "data/processed"
PERIODS = {"P1": (2005, 2011), "P2": (2012, 2017), "P3": (2018, 2023)}
LABELS = {"negative": 0, "neutral": 1, "positive": 2}  # 1-2 / 3 / 4-5 stars
PER_CLASS = 15000
MIN_WORDS, MAX_WORDS = 5, 500
SPLIT = (0.70, 0.15, 0.15)

# Model
MAX_LEN = 256
EMBED_DIM = 100  # must match the pretrained vectors (GloVe 100d); was 128 with random init

# Pretrained word embeddings (set to None to go back to random initialization)
PRETRAINED_EMBEDDING = "glove-wiki-gigaword-100"  # gensim-data name, ~128 MB download
FREEZE_EMBEDDING = False  # False = fine-tune the GloVe vectors during training
HIDDEN_DIM = 128
NUM_CLASSES = 3
DROPOUT = 0.3
MODEL_TYPES = ["rnn", "lstm", "gru"]

# Training
BATCH_SIZE = 64
LR = 1e-3
EPOCHS = 8
CLIP_NORM = 1.0

# Results directories
RESULTS_DIR = "results"

MACRO_F1_DIR = os.path.join(RESULTS_DIR, "macro_f1")
TEMPORAL_DROP_DIR = os.path.join(RESULTS_DIR, "temporal_drop")
RETRAINING_GAP_DIR = os.path.join(RESULTS_DIR, "retraining_gap")
CLASS_METRICS_DIR = os.path.join(RESULTS_DIR, "class_metrics")
CONFUSION_DIR = os.path.join(RESULTS_DIR, "confusion_matrices")
PREDICTIONS_DIR = os.path.join(RESULTS_DIR, "predictions")
PROBABILITY_DIR = os.path.join(RESULTS_DIR, "probability")
FIGURE_DIR = os.path.join(RESULTS_DIR, "figures")
DEMO_DIR = os.path.join(RESULTS_DIR, "demo")

# Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Output directories
CHECKPOINT_DIR = "checkpoints"
LOG_DIR = "logs"

for directory in [
    RESULTS_DIR,
    MACRO_F1_DIR,
    TEMPORAL_DROP_DIR,
    RETRAINING_GAP_DIR,
    CLASS_METRICS_DIR,
    CONFUSION_DIR,
    PREDICTIONS_DIR,
    PROBABILITY_DIR,
    FIGURE_DIR,
    DEMO_DIR,
    CHECKPOINT_DIR,
    LOG_DIR,
]:
    os.makedirs(directory, exist_ok=True)
