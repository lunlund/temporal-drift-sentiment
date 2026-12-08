"""Shared utility functions for temporal drift experiments."""

import os
import random

import numpy as np
import torch

from src import config


def set_seed(seed=config.SEED):
    """Set random seeds for reproducibility."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def check_data():
    """Check whether the processed datasets are available."""

    for period in config.PERIODS:

        path = os.path.join(
            config.PROCESSED_DIR,
            f"{period}.csv"
        )

        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"Processed dataset not found: {path}. "
                "Run python -m src.prepare_data first."
            )

    print("All processed datasets are available.")