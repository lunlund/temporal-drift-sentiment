"""TF-IDF + Logistic Regression baseline: fit per train period, test on all 3.

Uses unigrams + bigrams so short negations like "not good" become one feature.
Output: results/baseline_f1.csv  (rows = train period, columns = test period, macro-F1)

Run from the repo root:  python src/baseline.py
"""

import os

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline

import config
from dataset import split_period


def main():
    periods = list(config.PERIODS)
    splits = {p: split_period(p) for p in periods}  # p -> (train, val, test)

    matrix = pd.DataFrame(index=periods, columns=periods, dtype=float)
    matrix.index.name = "train \\ test"

    for train_p in periods:
        train, val, _ = splits[train_p]
        model = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), lowercase=True),
            LogisticRegression(max_iter=1000, random_state=config.SEED),
        )
        model.fit(train["text"], train["label"])

        val_f1 = f1_score(val["label"], model.predict(val["text"]), average="macro")
        print(f"Trained on {train_p}: val macro-F1 = {val_f1:.3f}")

        for test_p in periods:
            test = splits[test_p][2]
            pred = model.predict(test["text"])
            matrix.loc[train_p, test_p] = f1_score(test["label"], pred, average="macro")

    print("\nTF-IDF + LR macro-F1 (rows = train period, columns = test period):")
    print(matrix.round(3).to_string())

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    out = os.path.join(config.RESULTS_DIR, "baseline_f1.csv")
    matrix.round(4).to_csv(out)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
