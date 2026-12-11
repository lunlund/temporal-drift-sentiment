"""Train 3 models x 3 periods = 9 runs; pick best epoch on same-period val set."""



"""Train RNN / LSTM / GRU models on temporal review datasets."""

import os
import csv
import random
import argparse

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from src import config
from src.utils import set_seed
from src.dataset import get_period_loaders
from src.model import RecurrentClassifier
from src.embeddings import build_embedding_matrix


def train_one_epoch(model, loader, criterion, optimizer, device):
    """Train the model for one epoch."""

    model.train()

    total_loss = 0.0
    all_predictions = []
    all_labels = []

    for x, lengths, labels in loader:
        x = x.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        logits = model(x, lengths)
        loss = criterion(logits, labels)

        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            config.CLIP_NORM
        )

        optimizer.step()

        total_loss += loss.item() * labels.size(0)

        predictions = torch.argmax(logits, dim=1)

        all_predictions.extend(predictions.detach().cpu().tolist())
        all_labels.extend(labels.detach().cpu().tolist())

    avg_loss = total_loss / len(loader.dataset)

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    return avg_loss, macro_f1


def evaluate_model(model, loader, criterion, device):
    """Evaluate the model on validation or test data."""

    model.eval()

    total_loss = 0.0
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for x, lengths, labels in loader:
            x = x.to(device)
            labels = labels.to(device)

            logits = model(x, lengths)
            loss = criterion(logits, labels)

            total_loss += loss.item() * labels.size(0)

            predictions = torch.argmax(logits, dim=1)

            all_predictions.extend(
                predictions.cpu().tolist()
            )
            all_labels.extend(
                labels.cpu().tolist()
            )

    avg_loss = total_loss / len(loader.dataset)

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    return avg_loss, macro_f1


def train_experiment(model_type, period):
    """Train one model on one temporal period."""

    print("\n" + "=" * 55)
    print(f"Model: {model_type.upper()} | Training period: {period}")
    print("=" * 55)

    set_seed()

    device = config.DEVICE

    # Load data
    train_loader, val_loader, test_loader, vocab = (
        get_period_loaders(period)
    )

    print(f"Vocabulary size: {len(vocab)}")
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")
    print(f"Device: {device}")

    # Pretrained embeddings (GloVe) aligned with this period's vocabulary
    pretrained_weights = None
    if config.PRETRAINED_EMBEDDING:
        pretrained_weights = build_embedding_matrix(vocab)

    # Initialize model
    model = RecurrentClassifier(
        vocab_size=len(vocab),
        model_type=model_type,
        pretrained_weights=pretrained_weights
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.LR
    )

    best_val_f1 = -1.0
    best_epoch = 0

    # Checkpoint path
    checkpoint_path = os.path.join(
        config.CHECKPOINT_DIR,
        f"{model_type}_{period}_best.pt"
    )

    # Training log path
    log_path = os.path.join(
        config.LOG_DIR,
        f"{model_type}_{period}_training.csv"
    )

    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(config.LOG_DIR, exist_ok=True)

    # Train for multiple epochs
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        writer.writerow([
            "epoch",
            "train_loss",
            "train_macro_f1",
            "val_loss",
            "val_macro_f1"
        ])

        for epoch in range(1, config.EPOCHS + 1):

            train_loss, train_f1 = train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device
            )

            val_loss, val_f1 = evaluate_model(
                model,
                val_loader,
                criterion,
                device
            )

            writer.writerow([
                epoch,
                train_loss,
                train_f1,
                val_loss,
                val_f1
            ])

            f.flush()

            print(
                f"Epoch [{epoch}/{config.EPOCHS}] "
                f"Train Loss: {train_loss:.4f} | "
                f"Train Macro-F1: {train_f1:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Macro-F1: {val_f1:.4f}"
            )

            # Save the best checkpoint based on validation Macro-F1
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_epoch = epoch

                torch.save(
                    {
                        "model_type": model_type,
                        "period": period,
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "vocab": vocab,
                        "val_macro_f1": best_val_f1,
                    },
                    checkpoint_path
                )

                print("  -> Best checkpoint saved.")

    print("\nExperiment completed.")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation Macro-F1: {best_val_f1:.4f}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Training log: {log_path}")

    return checkpoint_path


def main():
    """Run all experiments or selected model/period experiments."""

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=config.MODEL_TYPES,
        default=None,
        help="Select one model: rnn, lstm, or gru"
    )

    parser.add_argument(
        "--period",
        choices=list(config.PERIODS.keys()),
        default=None,
        help="Select one training period: P1, P2, or P3"
    )

    args = parser.parse_args()

    model_types = (
        [args.model] if args.model else config.MODEL_TYPES
    )

    periods = (
        [args.period] if args.period else list(config.PERIODS.keys())
    )

    for model_type in model_types:
        for period in periods:
            train_experiment(model_type, period)


if __name__ == "__main__":
    main()
