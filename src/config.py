"""Shared settings for the whole project (from the proposal)."""
import os
import torch


SEED = 42

# Data
RAW_FILE = "data/raw/Movies_and_TV.jsonl.gz"
PROCESSED_DIR = "data/processed"
PERIODS = {"P1": (2005, 2011), "P2": (2012, 2017), "P3": (2018, 2023)}
LABELS = {"negative": 0, "neutral": 1, "positive": 2}  # 1-2 / 3 / 4-5 stars
PER_CLASS = 500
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

RESULTS_DIR = "results"

# Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Output directories
CHECKPOINT_DIR = "checkpoints"
LOG_DIR = "logs"

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
