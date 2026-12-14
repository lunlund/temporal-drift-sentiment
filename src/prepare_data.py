"""Stream the raw JSONL.GZ file and build balanced P1/P2/P3 CSVs.

Steps: stream -> keep rating/text/timestamp -> assign period + label
-> filter 5-500 words -> reservoir sample per (period, label)
-> dedupe -> sample PER_CLASS each -> save P1.csv, P2.csv, P3.csv, all_periods.csv

Run from the repo root: python -m src.prepare_data --data large|small
"""

import argparse
import gzip
import json
import os
import random
from datetime import datetime, timezone

import pandas as pd

from src import config

def year_to_period(year):
    for name, (start, end) in config.PERIODS.items():
        if start <= year <= end:
            return name
    return None


def rating_to_label(rating):
    if rating <= 2:
        return "negative"
    if rating == 3:
        return "neutral"
    return "positive"


def clean_text(text):
    return " ".join(text.replace("<br />", " ").replace("<br/>", " ").split())


def stream_and_sample():
    """One pass over the file; reservoir-sample each of the 9 (period, label) groups."""
    rng = random.Random(config.SEED)
    pools = {(p, l): [] for p in config.PERIODS for l in config.LABELS}
    seen = {k: 0 for k in pools}

    with gzip.open(config.RAW_FILE, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if i % 1_000_000 == 0:
                print(f"  scanned {i:,} lines")
            r = json.loads(line)
            year = datetime.fromtimestamp(r["timestamp"] / 1000, tz=timezone.utc).year
            period = year_to_period(year)
            if period is None:
                continue
            text = clean_text(r.get("text") or "")
            n_words = len(text.split())
            if not (config.MIN_WORDS <= n_words <= config.MAX_WORDS):
                continue

            key = (period, rating_to_label(r["rating"]))
            row = {"period": period, "year": year, "rating": int(r["rating"]),
                   "label": key[1], "text": text}
            seen[key] += 1
            if len(pools[key]) < config.POOL_SIZE:
                pools[key].append(row)
            else:
                j = rng.randrange(seen[key])
                if j < config.POOL_SIZE:
                    pools[key][j] = row
    return pools, seen


def main():
    print(f"Reading {config.RAW_FILE} ...")
    pools, seen = stream_and_sample()

    # Dedupe each pool, then use the largest common size (capped at PER_CLASS).
    unique = {k: pd.DataFrame(v).drop_duplicates("text") for k, v in pools.items()}
    n = min(config.PER_CLASS, *(len(df) for df in unique.values()))

    os.makedirs(config.PROCESSED_DIR, exist_ok=True)
    counts, parts = [], []
    for period in config.PERIODS:
        df = pd.concat(
            [unique[(period, l)].sample(n=n, random_state=config.SEED) for l in config.LABELS]
        ).sample(frac=1, random_state=config.SEED).reset_index(drop=True)
        df.to_csv(os.path.join(config.PROCESSED_DIR, f"{period}.csv"), index=False)
        parts.append(df)
        for l in config.LABELS:
            counts.append({"period": period, "label": l, "eligible": seen[(period, l)],
                           "unique_candidates": len(unique[(period, l)]), "sampled": n})

    pd.concat(parts).to_csv(os.path.join(config.PROCESSED_DIR, "all_periods.csv"), index=False)
    counts = pd.DataFrame(counts)
    counts.to_csv(os.path.join(config.PROCESSED_DIR, "sample_counts.csv"), index=False)
    print(counts.to_string(index=False))
    print(f"\nDone: {n} per class -> {3 * n} per period, {9 * n} total.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the balanced period CSVs")
    parser.add_argument(
        "--data",
        choices=list(config.DATASETS.keys()),
        default=config.DEFAULT_DATASET,
        help="Dataset size: small (500/class) or large (15,000/class). "
             f"Default: {config.DEFAULT_DATASET}."
    )

    config.set_dataset(parser.parse_args().data)
    main()
