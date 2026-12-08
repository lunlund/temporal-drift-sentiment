"""Tokenizer, vocabulary (train split only), 70/15/15 split, DataLoaders."""

import os
import re

import pandas as pd
from sklearn.model_selection import train_test_split

import config


def load_period(period):
    return pd.read_csv(os.path.join(config.PROCESSED_DIR, f"{period}.csv"))


def split_period(period):
    """Stratified 70/15/15 train/val/test split of one period (seed 42).

    Shared by the baseline and the neural models so every model sees the same split.
    """
    df = load_period(period)
    _, val_ratio, test_ratio = config.SPLIT

    train, rest = train_test_split(
        df,
        test_size=val_ratio + test_ratio,
        stratify=df["label"],
        random_state=config.SEED
    )

    val, test = train_test_split(
        rest,
        test_size=test_ratio / (val_ratio + test_ratio),
        stratify=rest["label"],
        random_state=config.SEED
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def tokenize(text):
    """Convert text to lowercase tokens and truncate to MAX_LEN."""
    text = text.lower().replace("’", "'")
    tokens = re.findall(r"[^\W_]+(?:'[^\W_]+)*", text)
    return tokens[:config.MAX_LEN]

# TODO: build_vocab(train_texts)
# TODO: encode + pad to MAX_LEN
# TODO: make_loader(...)
