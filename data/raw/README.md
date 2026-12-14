# Raw Data

This folder holds the original review file. It is **not committed** (2.4 GB). You only need it to rebuild the sampled CSVs; the processed data used in all experiments is already in `data/processed/` (large) and `data/processed_small/` (small).

## Dataset

- **Name:** Amazon Reviews 2023, `Movies_and_TV` category
- **Source:** McAuley Lab, University of California San Diego. Website: https://amazon-reviews-2023.github.io/
- **Paper:** Hou et al. (2024). *Bridging Language and Items for Retrieval and Recommendation*. [arXiv:2403.03952](https://arxiv.org/abs/2403.03952)
- **File:** `Movies_and_TV.jsonl.gz`, one JSON review per line
- **Fields used:** `rating` (1–5 stars), `text` (review body), `timestamp` (Unix time in milliseconds)

## Download

From the repository root:

```bash
curl -L -o data/raw/Movies_and_TV.jsonl.gz https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/Movies_and_TV.jsonl.gz
```

## Rebuild the processed CSVs

```bash
python -m src.prepare_data --data large   # -> data/processed/        (15,000 reviews per class per period)
python -m src.prepare_data --data small   # -> data/processed_small/  (500 reviews per class per period)
```

`src/prepare_data.py` streams the file, assigns each review to a period (P1 2005–2011, P2 2012–2017, P3 2018–2023) and a label (1–2★ negative, 3★ neutral, 4–5★ positive), keeps reviews with 5–500 words, removes duplicate texts, and samples a balanced set with seed 42. `sample_counts.csv` in the output folder records how many reviews were eligible and sampled in each group.
