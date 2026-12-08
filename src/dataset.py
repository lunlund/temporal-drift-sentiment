"""Tokenizer, vocabulary (train split only), 70/15/15 split, DataLoaders."""

import os
import re

from collections import Counter

import torch
from torch.utils.data import TensorDataset, DataLoader

import pandas as pd
from sklearn.model_selection import train_test_split

import config

# Special tokens for padding and unknown words
PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
PAD_IDX = 0
UNK_IDX = 1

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


def build_vocab(texts):
    """Build a vocabulary using training texts only."""
    counter = Counter()

    for text in texts:
        counter.update(tokenize(text))

    vocab = {
        PAD_TOKEN: PAD_IDX,
        UNK_TOKEN: UNK_IDX,
    }

    for token, _ in counter.most_common():
        vocab[token] = len(vocab)

    return vocab


def encode(text, vocab):
    """Convert text to token IDs and pad to MAX_LEN."""
    tokens = tokenize(text)

    ids = [
        vocab.get(token, UNK_IDX)
        for token in tokens
    ]

    # Keep at least one token for empty sequences
    if not ids:
        ids = [UNK_IDX]

    length = len(ids)

    # Pad sequences to a fixed length
    ids += [PAD_IDX] * (config.MAX_LEN - length)

    return ids, length


def make_loader(df, vocab, shuffle=False):
    """Create a DataLoader for a given dataset and vocabulary."""
    sequences = []
    lengths = []

    for text in df["text"]:
        ids, length = encode(text, vocab)
        sequences.append(ids)
        lengths.append(length)

    # Convert sentiment labels to integer class IDs
    labels = df["label"].map(config.LABELS).tolist()

    dataset = TensorDataset(
        torch.tensor(sequences, dtype=torch.long),
        torch.tensor(lengths, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
    )

    return DataLoader(
        dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=shuffle,
    )
