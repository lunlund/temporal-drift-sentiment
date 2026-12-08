"""TF-IDF + Logistic Regression baseline: fit per train period, test on all 3.

Uses unigrams + bigrams so short negations like "not good" become one feature.

Outputs:
    results/baseline_f1.csv
    results/baseline_predictions.csv
    results/baseline_probability_summary.csv

Run from the repo root: python src/baseline.py
"""

import os
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline

from src import config
from src.dataset import split_period, tokenize


def main():
    periods = list(config.PERIODS)
    splits = {p: split_period(p) for p in periods}  # p -> (train, val, test)

    matrix = pd.DataFrame(index=periods, columns=periods, dtype=float)
    matrix.index.name = "train \\ test"
    
    predictions = []

    for train_p in periods:
        train, val, _ = splits[train_p]
        model = make_pipeline(
            TfidfVectorizer(
                ngram_range=(1, 2),
                tokenizer=tokenize,
                token_pattern=None,  # Use the custom tokenizer instead of the default one
                lowercase=False,  # Lowercase conversion is already handled by tokenize()
            ),
            LogisticRegression(max_iter=1000, random_state=config.SEED),
        )
        model.fit(train["text"], train["label"])

        val_f1 = f1_score(val["label"], model.predict(val["text"]), average="macro")
        print(f"Trained on {train_p}: val macro-F1 = {val_f1:.3f}")

        for test_p in periods:
            test = splits[test_p][2]

            pred = model.predict(test["text"])
            probs = model.predict_proba(test["text"])

            matrix.loc[train_p, test_p] = f1_score(
                test["label"], pred, average="macro"
            )

            class_to_idx = {
                label: i for i, label in enumerate(model.classes_)
            }

            for i, true_label in enumerate(test["label"]):
                predictions.append({
                    "train_period": train_p,
                    "test_period": test_p,
                    "sample_id": i,
                    "true_label": true_label,
                    "predicted_label": pred[i],
                    "prob_negative": probs[i, class_to_idx["negative"]],
                    "prob_neutral": probs[i, class_to_idx["neutral"]],
                    "prob_positive": probs[i, class_to_idx["positive"]],
                    "ground_truth_prob": probs[i, class_to_idx[true_label]],
                })

    print("\nTF-IDF + LR macro-F1 (rows = train period, columns = test period):")
    print(matrix.round(3).to_string())

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    out = os.path.join(config.RESULTS_DIR, "baseline_f1.csv")
    matrix.round(4).to_csv(out)
    print(f"\nSaved to {out}")
    
    # Save individual predictions
    predictions_df = pd.DataFrame(predictions)
    predictions_df.to_csv(
        os.path.join(config.RESULTS_DIR, "baseline_predictions.csv"),
        index=False,
    )

    # Calculate ground-truth probability statistics
    summary = predictions_df.groupby(
        ["train_period", "test_period"]
    )["ground_truth_prob"].agg(
        mean="mean",
        median="median",
        std="std",
        mean_log_prob=lambda x: np.log(
            np.clip(x, 1e-12, 1.0)
        ).mean(),
    ).reset_index()

    summary.to_csv(
        os.path.join(config.RESULTS_DIR, "baseline_probability_summary.csv"),
        index=False,
    )


if __name__ == "__main__":
    main()
