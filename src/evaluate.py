"""Build 3x3 macro-F1 matrices, temporal drop, retraining gap; save to results/."""

import os
import csv
import argparse

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    f1_score,
    precision_recall_fscore_support,
    confusion_matrix
)

from src import config
from src.dataset import split_period, make_loader
from src.models import RecurrentClassifier


def evaluate_checkpoint(model_type, train_period, test_period):
    """
    Evaluate a model trained on one period
    using the test set of another period.
    """

    checkpoint_path = os.path.join(
        config.CHECKPOINT_DIR,
        f"{model_type}_{train_period}_best.pt"
    )

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    device = config.DEVICE

    # Load the trained checkpoint and its original vocabulary
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    vocab = checkpoint["vocab"]

    # Obtain the test split of the target period.
    # Do NOT build a new vocabulary from the target period.
    _, _, test_df = split_period(test_period)

    test_loader = make_loader(
        test_df,
        vocab,
        shuffle=False
    )

    # Initialize the model using the training vocabulary
    model = RecurrentClassifier(
        vocab_size=len(vocab),
        model_type=model_type
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    all_predictions = []
    all_labels = []
    all_probabilities = []

    with torch.no_grad():
        for x, lengths, labels in test_loader:
            x = x.to(device)
            labels = labels.to(device)

            logits = model(x, lengths)

            probabilities = torch.softmax(logits, dim=1)
            predictions = torch.argmax(logits, dim=1)

            all_probabilities.extend(
                probabilities.cpu().tolist()
            )

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_labels.extend(
                labels.cpu().tolist()
            )

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    precision, recall, class_f1, support = (
        precision_recall_fscore_support(
            all_labels,
            all_predictions,
            labels=[0, 1, 2],
            zero_division=0
        )
    )

    cm = confusion_matrix(
        all_labels,
        all_predictions,
        labels=[0, 1, 2]
    )

    return {
        "macro_f1": macro_f1,
        "precision": precision,
        "recall": recall,
        "class_f1": class_f1,
        "support": support,
        "confusion_matrix": cm,
        "predictions": all_predictions,
        "labels": all_labels,
        "probabilities": all_probabilities
    }


def save_class_metrics(model_type, results):
    """Save per-class precision, recall and F1 scores."""

    rows = []

    class_names = ["negative", "neutral", "positive"]

    for train_period in config.PERIODS:
        for test_period in config.PERIODS:

            result = results[(train_period, test_period)]

            for i, class_name in enumerate(class_names):
                rows.append({
                    "model": model_type,
                    "train_period": train_period,
                    "test_period": test_period,
                    "class": class_name,
                    "precision": result["precision"][i],
                    "recall": result["recall"][i],
                    "f1": result["class_f1"][i],
                    "support": result["support"][i]
                })

    df = pd.DataFrame(rows)

    output_path = os.path.join(
        config.RESULTS_DIR,
        f"{model_type}_class_metrics.csv"
    )

    df.to_csv(output_path, index=False)

    print(f"Class metrics saved: {output_path}")


def save_confusion_matrices(model_type, results):
    """Save one confusion matrix for each train/test combination."""

    class_names = ["negative", "neutral", "positive"]

    for train_period in config.PERIODS:
        for test_period in config.PERIODS:

            cm = results[
                (train_period, test_period)
            ]["confusion_matrix"]

            df = pd.DataFrame(
                cm,
                index=class_names,
                columns=class_names
            )

            df.index.name = "Actual / Predicted"

            output_path = os.path.join(
                config.RESULTS_DIR,
                f"{model_type}_{train_period}_{test_period}_confusion.csv"
            )

            df.to_csv(output_path)


def save_probability_results(model_type, results):
    """Save individual predictions and ground-truth probability statistics."""

    rows = []

    idx_to_label = {
        idx: label for label, idx in config.LABELS.items()
    }

    for train_period in config.PERIODS:
        for test_period in config.PERIODS:

            result = results[(train_period, test_period)]

            labels = result["labels"]
            predictions = result["predictions"]
            probabilities = result["probabilities"]

            for i, true_label in enumerate(labels):

                probs = probabilities[i]

                rows.append({
                    "train_period": train_period,
                    "test_period": test_period,
                    "sample_id": i,
                    "true_label": idx_to_label[true_label],
                    "predicted_label": idx_to_label[predictions[i]],
                    "prob_negative": probs[config.LABELS["negative"]],
                    "prob_neutral": probs[config.LABELS["neutral"]],
                    "prob_positive": probs[config.LABELS["positive"]],
                    "ground_truth_prob": probs[true_label]
                })

    # Save individual predictions
    predictions_df = pd.DataFrame(rows)

    predictions_path = os.path.join(
        config.RESULTS_DIR,
        f"{model_type}_predictions.csv"
    )

    predictions_df.to_csv(predictions_path, index=False)

    print(f"Predictions saved: {predictions_path}")

    # Calculate ground-truth probability statistics
    summary = predictions_df.groupby(
        ["train_period", "test_period"]
    )["ground_truth_prob"].agg(
        mean="mean",
        median="median",
        std="std",
        mean_log_prob=lambda x: np.log(
            np.clip(x, 1e-12, 1.0)
        ).mean()
    ).reset_index()

    summary_path = os.path.join(
        config.RESULTS_DIR,
        f"{model_type}_probability_summary.csv"
    )

    summary.to_csv(summary_path, index=False)

    print(f"Probability summary saved: {summary_path}")


def run_evaluation(model_type):
    """Run the complete 3x3 cross-period evaluation."""

    print("\n" + "=" * 60)
    print(f"Cross-period evaluation: {model_type.upper()}")
    print("=" * 60)

    os.makedirs(config.RESULTS_DIR, exist_ok=True)

    periods = list(config.PERIODS.keys())

    results = {}

    # Evaluate all 3 training periods against all 3 test periods
    for train_period in periods:

        for test_period in periods:

            print(
                f"Evaluating {model_type.upper()} "
                f"trained on {train_period}, "
                f"tested on {test_period}..."
            )

            result = evaluate_checkpoint(
                model_type,
                train_period,
                test_period
            )

            results[(train_period, test_period)] = result

            print(
                f"Macro-F1: {result['macro_f1']:.4f}"
            )

    # Build the 3x3 Macro-F1 matrix
    f1_matrix = pd.DataFrame(
        index=periods,
        columns=periods,
        dtype=float
    )

    f1_matrix.index.name = "Train / Test"
    f1_matrix.columns.name = "Test Period"

    for train_period in periods:
        for test_period in periods:

            f1_matrix.loc[train_period, test_period] = (
                results[(train_period, test_period)]["macro_f1"]
            )

    matrix_path = os.path.join(
        config.RESULTS_DIR,
        f"{model_type}_macro_f1_matrix.csv"
    )

    f1_matrix.to_csv(matrix_path)

    print("\nMacro-F1 Matrix:")
    print(f1_matrix.round(4))
    print(f"Saved: {matrix_path}")

    # Temporal Drop:
    # Same-period F1 minus cross-period F1
    temporal_drop = pd.DataFrame(
        index=periods,
        columns=periods,
        dtype=float
    )

    temporal_drop.index.name = "Train / Test"

    for train_period in periods:

        same_period_f1 = f1_matrix.loc[
            train_period, train_period
        ]

        for test_period in periods:

            if train_period == test_period:
                temporal_drop.loc[
                    train_period, test_period
                ] = 0.0
            else:
                temporal_drop.loc[
                    train_period, test_period
                ] = (
                    same_period_f1 -
                    f1_matrix.loc[train_period, test_period]
                )

    temporal_path = os.path.join(
        config.RESULTS_DIR,
        f"{model_type}_temporal_drop.csv"
    )

    temporal_drop.to_csv(temporal_path)

    print("\nTemporal Drop:")
    print(temporal_drop.round(4))
    print(f"Saved: {temporal_path}")

    # Retraining Gap:
    # Target-period model F1 minus earlier model F1
    retraining_rows = []

    for target_period in periods:

        target_model_f1 = f1_matrix.loc[
            target_period, target_period
        ]

        target_index = periods.index(target_period)

        for earlier_period in periods[:target_index]:

            earlier_model_f1 = f1_matrix.loc[
                earlier_period, target_period
            ]

            gap = target_model_f1 - earlier_model_f1

            retraining_rows.append({
                "target_period": target_period,
                "earlier_training_period": earlier_period,
                "target_model_f1": target_model_f1,
                "earlier_model_f1": earlier_model_f1,
                "retraining_gap": gap
            })

    retraining_df = pd.DataFrame(retraining_rows)

    retraining_path = os.path.join(
        config.RESULTS_DIR,
        f"{model_type}_retraining_gap.csv"
    )

    retraining_df.to_csv(
        retraining_path,
        index=False
    )

    print("\nRetraining Gap:")
    print(retraining_df.round(4))
    print(f"Saved: {retraining_path}")

    # Save class-level metrics and confusion matrices
    save_class_metrics(model_type, results)

    save_confusion_matrices(model_type, results)

    # Save predictions and ground-truth probability statistics
    save_probability_results(model_type, results)

    print("\nEvaluation completed successfully.")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=config.MODEL_TYPES,
        default=None,
        help="Select rnn, lstm, or gru. Default: all models."
    )

    args = parser.parse_args()

    model_types = (
        [args.model]
        if args.model
        else config.MODEL_TYPES
    )

    for model_type in model_types:
        run_evaluation(model_type)


if __name__ == "__main__":
    main()
