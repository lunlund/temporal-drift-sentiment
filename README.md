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
- **Sample:** 500 reviews per class per period, resulting in 1,500 reviews per period and 4,500 reviews in total
- **Filtering:** 5–500 words, remove duplicate texts, max sequence length 256
- **Split:** stratified 70 / 15 / 15 (train / val / test) within each period, resulting in 1,050 training, 225 validation, and 225 test reviews per period. Vocabulary is built from training data only
- **Seed:** 42

The sampled CSVs are **already in the repo** (`data/processed/`), so teammates can start from them directly:

| File | Content |
|---|---|
| `P1.csv` / `P2.csv` / `P3.csv` | balanced sample for one period (columns: `period, year, rating, label, text`) |
| `all_periods.csv` | the three files stacked together |
| `sample_counts.csv` | eligible / unique / sampled counts for all 9 period × label groups |

Only needed to rebuild them: download the raw file (2.4 GB, not committed) into `data/raw/` and run `python -m src.prepare_data`.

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
| Random seed | 42 |
| Checkpoint selection | Highest validation Macro-F1 |

3 periods × 3 recurrent architectures = **9 neural training runs**. Each model is trained for 8 epochs, and the checkpoint with the highest validation Macro-F1 is retained for evaluation.

Each pretrained model is evaluated on all three period test sets, resulting in **27 neural cross-period evaluations**. The TF-IDF + Logistic Regression baseline provides 9 additional evaluations.

## Evaluation

- **Macro-F1** in a 3 × 3 matrix per model (rows = train period, columns = test period)
- **Temporal drop** = same-period F1 − cross-period F1
- **Retraining gap** = F1 of model trained on target period − F1 of earlier model on that target period
- Per-class precision / recall / F1 and confusion matrices where useful
- **Ground-truth probability:** probability assigned to the true sentiment label for each test review
- **Probability statistics:** mean, median, standard deviation, and mean log-probability across each train/test period combination
- **Probability distributions:** comparison of ground-truth probability distributions across test periods

## Repository Structure

```
├── data/
│   ├── raw/                  # Raw dataset
│   └── processed/            # Sampled and balanced review datasets
├── checkpoints/              # Pretrained model checkpoints
├── logs/                     # Training and validation metrics
├── notebooks/                # Notebook workspace
├── src/
│   ├── config.py             # Shared experiment configurations
│   ├── prepare_data.py       # Data filtering and reservoir sampling
│   ├── dataset.py            # Tokenization, vocabulary, and data loaders
│   ├── model.py              # RNN, LSTM, and GRU classifiers
│   ├── baseline.py           # TF-IDF + Logistic Regression baseline
│   ├── train.py              # Neural model training
│   ├── evaluate.py           # Cross-period evaluation and probability analysis
│   ├── visualize.py          # Experimental result visualization
│   ├── demo.py               # Pretrained model inference demo
│   ├── utils.py              # Shared utility functions
│   └── main.py               # Unified experiment pipeline
├── results/
│   ├── class_metrics/        # Per-class precision, recall, and F1
│   ├── confusion_matrices/   # Cross-period confusion matrices
│   ├── demo/                 # Pretrained model inference results
│   ├── figures/              # Generated experimental figures
│   ├── macro_f1/             # Cross-period Macro-F1 matrices
│   ├── predictions/          # Individual predictions and probabilities
│   ├── probability/          # Ground-truth probability statistics
│   ├── retraining_gap/       # Performance gains from retraining
│   └── temporal_drop/        # Cross-period performance drops
├── requirements.txt
└── README.md
```

## Quick Start

### Installation

Run the following commands from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For Windows, activate the virtual environment using `.venv\Scripts\activate`.

The processed datasets are included in the repository, so downloading the original dataset is not required.

### Run the Full Experiment

```bash
python -m src.main
```

This runs the baseline, neural model training, cross-period evaluation, and visualization sequentially.

### Run Individual Stages

```bash
# Run the TF-IDF + Logistic Regression baseline
python -m src.main --stage baseline

# Train all nine recurrent models
python -m src.main --stage train

# Run cross-period evaluation
python -m src.main --stage evaluate

# Generate experimental figures
python -m src.main --stage visualize
```

### Run a Specific Model or Period

```bash
# Train an LSTM on P2
python -m src.main --stage train --model lstm --period P2

# Evaluate all LSTM checkpoints across the three test periods
python -m src.main --stage evaluate --model lstm
```

Training checkpoints and training logs are saved in `checkpoints/` and `logs/`, respectively. Evaluation results are organized into subdirectories under `results/` by metric type, and generated figures are saved in `results/figures/`.

Running training or evaluation again may overwrite existing experiment outputs.

## Pretrained Models

Nine pretrained recurrent model checkpoints are provided, covering all three architectures and training periods.

| Model | P1 (2005–2011) | P2 (2012–2017) | P3 (2018–2023) |
|---|---|---|---|
| Vanilla RNN | [Download](checkpoints/rnn_P1_best.pt?raw=true) | [Download](checkpoints/rnn_P2_best.pt?raw=true) | [Download](checkpoints/rnn_P3_best.pt?raw=true) |
| LSTM | [Download](checkpoints/lstm_P1_best.pt?raw=true) | [Download](checkpoints/lstm_P2_best.pt?raw=true) | [Download](checkpoints/lstm_P3_best.pt?raw=true) |
| GRU | [Download](checkpoints/gru_P1_best.pt?raw=true) | [Download](checkpoints/gru_P2_best.pt?raw=true) | [Download](checkpoints/gru_P3_best.pt?raw=true) |

Each checkpoint contains the trained model parameters and the vocabulary associated with its training period.

## Demo

The demo loads a pretrained model and performs sentiment classification without additional training.

### Sample Reviews

```bash
python -m src.demo --model lstm --period P2
```

Expected output:

| Sample review | Predicted sentiment | Negative | Neutral | Positive |
|---|---|---:|---:|---:|
| This movie was absolutely amazing. The acting and storyline were excellent. | positive | 0.3177 | 0.1507 | 0.5316 |
| The movie was okay. Some scenes were interesting, but others were boring. | neutral | 0.1441 | 0.8477 | 0.0082 |
| This was a terrible movie. The plot made no sense and the acting was disappointing. | negative | 0.9288 | 0.0604 | 0.0107 |

The predictions are saved to `results/demo/demo_lstm_P2.csv`.

### Custom Review

```bash
python -m src.demo --model lstm --period P2 \
    --text "The acting was excellent, but the story was predictable."
```

Expected prediction: `neutral`, with a probability of approximately 0.8889.

### Available Options

```bash
python -m src.demo --help
```

- `--model`: `rnn`, `lstm`, or `gru` (default: `lstm`)
- `--period`: `P1`, `P2`, or `P3` (default: `P3`)
- `--text`: custom review text (default: three sample reviews)

Demo results are saved to `results/demo/demo_<model>_<period>.csv`. Running the demo again with the same model and period overwrites the corresponding CSV file.

## Task Split

| Member | Responsibility |
|---|---|
| Lun Jing | TBD |
| Ziyang Zhang | Shared model architecture and training framework for RNN, LSTM, and GRU; LSTM implementation and training across P1, P2, and P3; LSTM cross-period evaluation |
| Yikun Yang | TBD |

## References

- Hou et al. (2024). *Bridging Language and Items for Retrieval and Recommendation*. [arXiv:2403.03952](https://arxiv.org/abs/2403.03952).
- [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/), McAuley Lab, University of California San Diego.
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html).
- [Scikit-learn Documentation](https://scikit-learn.org/stable/).