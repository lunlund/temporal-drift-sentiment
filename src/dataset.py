
"""Tokenizer, vocabulary (train split only), 70/15/15 split, DataLoaders."""

import os
import re
from collections import Counter

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

from src import config

# Special tokens
PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"

PAD_IDX = 0
UNK_IDX = 1


def load_period(period):
    """Load one temporal period from its processed CSV file."""
    return pd.read_csv(
        os.path.join(config.PROCESSED_DIR, f"{period}.csv")
    )


def split_period(period):
    """Stratified train/val/test split shared by all models."""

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

    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True)
    )


def tokenize(text):
    """Convert text to lowercase tokens and truncate to MAX_LEN."""
    text = str(text).lower().replace("’", "'")
    tokens = re.findall(r"[^\W_]+(?:'[^\W_]+)*", text)
    return tokens[:config.MAX_LEN]


def build_vocab(train_texts):
    """Build vocabulary using training texts only."""

    counter = Counter()

    for text in train_texts:
        counter.update(tokenize(text))

    vocab = {
        PAD_TOKEN: PAD_IDX,
        UNK_TOKEN: UNK_IDX
    }

    for word, _ in counter.most_common():
        if word not in vocab:
            vocab[word] = len(vocab)

    return vocab


def encode_and_pad(text, vocab, max_len=None):
    """Convert text into token IDs and pad/truncate to max_len."""

    if max_len is None:
        max_len = config.MAX_LEN

    tokens = tokenize(text)

    token_ids = [
        vocab.get(token, UNK_IDX)
        for token in tokens
    ]

    token_ids = token_ids[:max_len]

    # Keep at least one token for empty sequences.
    if not token_ids:
        token_ids = [UNK_IDX]

    # Keep original sequence length before padding.
    length = len(token_ids)

    token_ids += [PAD_IDX] * (max_len - length)

    return token_ids, length


class ReviewDataset(Dataset):
    """PyTorch Dataset for movie and TV reviews."""

    def __init__(self, dataframe, vocab):
        self.texts = dataframe["text"].fillna("").tolist()
        self.labels = [
            config.LABELS[label]
            for label in dataframe["label"].tolist()
        ]

        self.vocab = vocab

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        token_ids, length = encode_and_pad(
            self.texts[index],
            self.vocab
        )

        return (
            torch.tensor(token_ids, dtype=torch.long),
            torch.tensor(length, dtype=torch.long),
            torch.tensor(self.labels[index], dtype=torch.long)
        )


def make_loader(dataframe, vocab, shuffle=False):
    """Create a PyTorch DataLoader."""

    dataset = ReviewDataset(dataframe, vocab)

    generator = torch.Generator()
    generator.manual_seed(config.SEED)

    return DataLoader(
        dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=shuffle,
        generator=generator if shuffle else None
    )


def get_period_loaders(period):
    """
    Create train, validation and test loaders for one period.

    Vocabulary is built using training texts only.
    """

    train_df, val_df, test_df = split_period(period)

    vocab = build_vocab(train_df["text"].fillna("").tolist())

    train_loader = make_loader(
        train_df, vocab, shuffle=True
    )

    val_loader = make_loader(
        val_df, vocab, shuffle=False
    )

    test_loader = make_loader(
        test_df, vocab, shuffle=False
    )

    return train_loader, val_loader, test_loader, vocab
