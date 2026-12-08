# Temporal Drift in Movie and TV Review Sentiment

**How Well Do RNN, LSTM, and GRU Models Age?**

EEP 596C Final Project — Lun Jing · Ziyang Zhang · Yikun Yang

## Research Question

How much does sentiment classification performance (macro-F1) decline as test reviews move further in time from the training period, and does this decline differ across vanilla RNN, LSTM, and GRU?

## Data

- **Dataset:** [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) (McAuley Lab, UCSD), `Movies_and_TV` category only. Hou et al. (2024), arXiv:2403.03952
- **Fields:** rating, review text, timestamp
- **Labels:** 1–2★ = negative, 3★ = neutral, 4–5★ = positive
- **Periods:** P1 = 2005–2011, P2 = 2012–2017, P3 = 2018–2023
- **Sample:** up to 500 reviews per class per period → 1,500 per period, 4,500 total
- **Filtering:** 5–500 words, remove duplicate texts, max sequence length 256
- **Split:** stratified 70 / 15 / 15 (train / val / test) inside each period; vocabulary from training data only
- **Seed:** 42

The sampled CSVs are **already in the repo** (`data/processed/`), so teammates can start from them directly:

| File | Content |
|---|---|
| `P1.csv` / `P2.csv` / `P3.csv` | balanced sample for one period (columns: `period, year, rating, label, text`) |
| `all_periods.csv` | the three files stacked together |
| `sample_counts.csv` | eligible / unique / sampled counts for all 9 period × label groups |

Only needed to rebuild them: download the raw file (2.4 GB, not committed) into `data/raw/` and run `python src/prepare_data.py`.

```bash
curl -L -o data/raw/Movies_and_TV.jsonl.gz https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/Movies_and_TV.jsonl.gz
```

## Models & Training

| Item | Setting |
|---|---|
| Models | Vanilla RNN, LSTM, GRU (+ TF-IDF + Logistic Regression baseline) |
| Embedding / Hidden | 128 / 128, one recurrent layer |
| Batch size | 64 |
| Optimizer | Adam, lr = 0.001 |
| Loss | Cross-entropy |
| Dropout | 0.3 |
| Gradient clipping | 1.0 |
| Epochs | up to 8 |

3 periods × 3 models = **9 training runs**. Each model is evaluated on all three period test sets.

## Evaluation

- **Macro-F1** in a 3 × 3 matrix per model (rows = train period, columns = test period)
- **Temporal drop** = same-period F1 − cross-period F1
- **Retraining gap** = F1 of model trained on target period − F1 of earlier model on that target period
- Per-class precision / recall / F1 and confusion matrices where useful

## Repository Structure

```
├── data/
│   ├── raw/              # Movies_and_TV.jsonl.gz (not committed)
│   └── processed/        # P1/P2/P3.csv, all_periods.csv, sample_counts.csv (committed)
├── notebooks/            # Colab notebook(s)
├── src/
│   ├── config.py         # all shared settings in one place
│   ├── prepare_data.py   # stream → filter → reservoir sample → CSVs
│   ├── dataset.py        # tokenizer, vocab, splits, DataLoader
│   ├── models.py         # RNN / LSTM / GRU classifier
│   ├── baseline.py       # TF-IDF + logistic regression
│   ├── train.py          # train the 9 neural runs
│   └── evaluate.py       # 3×3 F1 matrices, drop, retraining gap
├── results/              # metrics tables and figures
└── requirements.txt
```

## Quick Start

```bash
pip install -r requirements.txt
# python src/prepare_data.py   # only if rebuilding the CSVs
python src/baseline.py
python src/train.py
python src/evaluate.py
```

## Task Split

| Member | Responsibility |
|---|---|
| Lun Jing | TBD |
| Ziyang Zhang | Shared model architecture and training framework for RNN, LSTM, and GRU; LSTM implementation and training across P1, P2, and P3; LSTM cross-period evaluation |
| Yikun Yang | TBD |
