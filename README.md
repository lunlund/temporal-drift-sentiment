# Temporal Drift in Movie and TV Review Sentiment

**How Well Do RNN, LSTM, and GRU Models Age?**

EEP 596C Final Project — Lun Jing · Ziyang Zhang · Yikun Yang

## Project Overview

Sentiment classifiers are trained on reviews from one point in time, but language keeps changing: new slang, new platforms, new ways of praising or complaining. This project measures **how well recurrent sentiment models "age"**. We train vanilla RNN, LSTM and GRU classifiers (plus a TF-IDF + Logistic Regression baseline) on Amazon Movies & TV reviews from three time periods (2005–2011, 2012–2017, 2018–2023), test every model on every period, and quantify the performance drop caused by temporal drift. We also repeat the whole experiment with a small (500/class) and a large (15,000/class) sample to see how data size changes the picture.

**Goals:**
1. Measure the cross-period Macro-F1 of each model (3 × 3 train/test matrix).
2. Compare how much RNN, LSTM and GRU degrade on newer or older reviews.
3. Quantify how much retraining on recent data recovers.
4. Compare the results between small and large training data.

## Research Question

How much does sentiment classification performance (macro-F1) decline as test reviews move further in time from the training period, and does this decline differ across vanilla RNN, LSTM, and GRU?

## Two Experiment Settings: Small vs. Large Data

We run the **same pipeline twice** to compare how dataset size affects the models and the temporal drift results. Everything else (models, hyperparameters, splits, seed) is identical.

| Setting | Reviews per class per period | Reviews per period | Data | Checkpoints | Results |
|---|---:|---:|---|---|---|
| `small` | 500 | 1,500 | `data/processed_small/` | `checkpoints/` | `results/` |
| `large` (default) | 15,000 | 45,000 | `data/processed/` | `checkpoints_more_data/` | `results_more_data/` |

Choose the setting with `--data small` or `--data large` (default) in `src.main`, `demo/demo.py` and `src.prepare_data`. Both result folders have exactly the same structure.

**Same-period Macro-F1 (train and test on the same period, averaged over P1/P2/P3):**

| Model | Small (500/class) | Large (15,000/class) |
|---|---:|---:|
| TF-IDF + LR baseline | 0.592 | 0.717 |
| Vanilla RNN | 0.395 | 0.635 |
| LSTM | 0.517 | 0.675 |
| GRU | 0.468 | 0.692 |

With 30× more data, all recurrent models improve by 0.16–0.24 Macro-F1 and get close to the baseline. With the large data, the recurrent models are more stable and the cross-period comparisons are easier to interpret. Temporal drift is modest, with a gap of 0.014 to 0.043 macro-F1 between the best and worst training period on each fixed test set.

## Data

- **Dataset:** [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) (McAuley Lab, UCSD), `Movies_and_TV` category only. Hou et al. (2024), arXiv:2403.03952
- **Fields:** rating, review text, timestamp
- **Labels:** 1–2★ = negative, 3★ = neutral, 4–5★ = positive
- **Periods:** P1 = 2005–2011, P2 = 2012–2017, P3 = 2018–2023
- **Sample:** `small` = 500 reviews per class per period (1,500 per period, 4,500 total); `large` = 15,000 reviews per class per period (45,000 per period, 135,000 total)
- **Filtering:** 5–500 words, remove duplicate texts, max sequence length 256
- **Split:** stratified 70 / 15 / 15 (train / val / test) within each period, resulting in 1,050 / 225 / 225 (small) or 31,500 / 6,750 / 6,750 (large) train / val / test reviews per period. Vocabulary is built from training data only
- **Seed:** 42

The sampled CSVs are **already in the repo** (`data/processed/` for large, `data/processed_small/` for small), so you can start from them directly:

| File | Content |
|---|---|
| `P1.csv` / `P2.csv` / `P3.csv` | balanced sample for one period (columns: `period, year, rating, label, text`) |
| `all_periods.csv` | the three files stacked together |
| `sample_counts.csv` | eligible / unique / sampled counts for all 9 period × label groups |

Only needed to rebuild them (see [`data/raw/README.md`](data/raw/README.md)): download the raw file (2.4 GB, not committed) into `data/raw/` and run `python -m src.prepare_data --data large` (or `--data small`).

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

### Supplementary: Gradient Clipping Check

The main results use a fixed gradient clipping norm of 1.0. As a small supplementary check, all three recurrent models were trained on P2 with clip norm 1.0, 5.0 and no clipping (single seed, validation macro-F1):

| Model | Clip 1.0 | Clip 5.0 | No clipping |
|-------|----------|----------|-------------|
| RNN   | 0.674    | 0.658    | 0.608       |
| LSTM  | 0.700    | 0.700    | 0.700       |
| GRU   | 0.712    | 0.712    | 0.713       |

LSTM and GRU were essentially unchanged. The vanilla RNN got worse as clipping was loosened, and its training became unstable without clipping. This suggests that a clip norm of 1.0 is not limiting model performance. The check covers one period and one seed, and larger clip values only, so it is not part of the main results. Run with python experiments/clip_test.py. Outputs are saved to experiments/clip_test/ and do not overwrite the main results.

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
│   ├── raw/
│   │   └── README.md         # Dataset description and download link (raw file not committed)
│   ├── processed/            # Large sample: 15,000 reviews per class per period
│   └── processed_small/      # Small sample: 500 reviews per class per period
├── checkpoints/              # Pretrained checkpoints, small data
├── checkpoints_more_data/    # Pretrained checkpoints, large data
├── logs/                     # Training and validation metrics, small data
├── demo/
│   ├── demo.py               # Demo script (python demo/demo.py)
│   └── sample_reviews.txt    # Demo input reviews (one per line)
├── experiments/
│   └── clip_test.py          # Supplementary gradient clipping check
├── src/
│   ├── config.py             # Hyperparameters, paths, small/large dataset settings
│   ├── prepare_data.py       # Data filtering and reservoir sampling
│   ├── dataset.py            # Tokenization, vocabulary, and data loaders
│   ├── model.py              # RNN, LSTM, and GRU classifiers
│   ├── baseline.py           # TF-IDF + Logistic Regression baseline
│   ├── train.py              # Neural model training
│   ├── evaluate.py           # Cross-period evaluation and probability analysis
│   ├── visualize.py          # Experimental result visualization
│   ├── demo.py               # Demo logic: load checkpoint, predict, save CSV
│   ├── utils.py              # Shared utility functions
│   └── main.py               # Unified experiment pipeline
├── results/
│   ├── class_metrics/        # Per-class precision, recall, and F1
│   ├── confusion_matrices/   # Cross-period confusion matrices
│   ├── demo/                 # Demo predictions (both data settings)
│   ├── figures/              # Generated experimental figures
│   ├── macro_f1/             # Cross-period Macro-F1 matrices
│   ├── predictions/          # Individual predictions and probabilities
│   ├── probability/          # Ground-truth probability statistics
│   ├── retraining_gap/       # Performance gains from retraining
│   └── temporal_drop/        # Cross-period performance drops
├── results_more_data/        # Same structure as results/ for the large data (+ logs/)
├── requirements.txt
└── README.md
```

## Quick Start

### Installation

Requires **Python 3.9+** (tested with Python 3.9.20). A CPU is enough; a CUDA GPU is used automatically if available.

```bash
# 1. Clone the repository (processed data and all pretrained checkpoints are included)
git clone https://github.com/lunlund/temporal-drift-sentiment.git
cd temporal-drift-sentiment

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate

# 3. Install the dependencies
pip install -r requirements.txt

# 4. Run the demo
python demo/demo.py
```

For Windows, activate the virtual environment using `.venv\Scripts\activate`.

The processed datasets are included in the repository, so downloading the original dataset is not required.

### Run the Full Experiment

```bash
python -m src.main                # large data (default)
python -m src.main --data small   # small data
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

Every command accepts `--data small|large`. Outputs go to the folders listed in the table under *Two Experiment Settings*: e.g. for the large data, checkpoints are saved in `checkpoints_more_data/`, logs in `results_more_data/logs/`, results and figures in `results_more_data/`. Running the full large pipeline takes about 1.5–2 hours on a laptop CPU; the small one takes a few minutes.

Running training or evaluation again may overwrite existing experiment outputs.

## Pretrained Models

Nine checkpoints are provided for each data setting (3 architectures × 3 training periods). Each checkpoint contains the trained model parameters and the vocabulary of its training period. They are stored in this repository, so cloning it is enough to run the demo; single files can also be downloaded from the links below and placed in the matching folder.

**Large data (default)** — folder `checkpoints_more_data/`

| Model | P1 (2005–2011) | P2 (2012–2017) | P3 (2018–2023) |
|---|---|---|---|
| Vanilla RNN | [Download](https://github.com/lunlund/temporal-drift-sentiment/raw/main/checkpoints_more_data/rnn_P1_best.pt) | [Download](https://github.com/lunlund/temporal-drift-sentiment/raw/main/checkpoints_more_data/rnn_P2_best.pt) | [Download](https://github.com/lunlund/temporal-drift-sentiment/raw/main/checkpoints_more_data/rnn_P3_best.pt) |
| LSTM | [Download](https://github.com/lunlund/temporal-drift-sentiment/raw/main/checkpoints_more_data/lstm_P1_best.pt) | [Download](https://github.com/lunlund/temporal-drift-sentiment/raw/main/checkpoints_more_data/lstm_P2_best.pt) | [Download](https://github.com/lunlund/temporal-drift-sentiment/raw/main/checkpoints_more_data/lstm_P3_best.pt) |
| GRU | [Download](https://github.com/lunlund/temporal-drift-sentiment/raw/main/checkpoints_more_data/gru_P1_best.pt) | [Download](https://github.com/lunlund/temporal-drift-sentiment/raw/main/checkpoints_more_data/gru_P2_best.pt) | [Download](https://github.com/lunlund/temporal-drift-sentiment/raw/main/checkpoints_more_data/gru_P3_best.pt) |

**Small data** — folder `checkpoints/`

| Model | P1 (2005–2011) | P2 (2012–2017) | P3 (2018–2023) |
|---|---|---|---|
| Vanilla RNN | [Download](https://github.com/lunlund/temporal-drift-sentiment/raw/main/checkpoints/rnn_P1_best.pt) | [Download](https://github.com/lunlund/temporal-drift-sentiment/raw/main/checkpoints/rnn_P2_best.pt) | [Download](https://github.com/lunlund/temporal-drift-sentiment/raw/main/checkpoints/rnn_P3_best.pt) |
| LSTM | [Download](https://github.com/lunlund/temporal-drift-sentiment/raw/main/checkpoints/lstm_P1_best.pt) | [Download](https://github.com/lunlund/temporal-drift-sentiment/raw/main/checkpoints/lstm_P2_best.pt) | [Download](https://github.com/lunlund/temporal-drift-sentiment/raw/main/checkpoints/lstm_P3_best.pt) |
| GRU | [Download](https://github.com/lunlund/temporal-drift-sentiment/raw/main/checkpoints/gru_P1_best.pt) | [Download](https://github.com/lunlund/temporal-drift-sentiment/raw/main/checkpoints/gru_P2_best.pt) | [Download](https://github.com/lunlund/temporal-drift-sentiment/raw/main/checkpoints/gru_P3_best.pt) |

To load a checkpoint in your own code:

```python
import torch
from src.model import RecurrentClassifier

ckpt = torch.load("checkpoints_more_data/lstm_P2_best.pt", map_location="cpu", weights_only=False)
model = RecurrentClassifier(vocab_size=len(ckpt["vocab"]), model_type="lstm")
model.load_state_dict(ckpt["model_state_dict"])
model.eval()
```

## Demo

`demo/demo.py` loads a pretrained checkpoint, classifies the sample reviews in `demo/sample_reviews.txt` (one review per line), prints the predictions and saves them to `results/demo/`. No training or data download is needed, and it works from any working directory.

### Sample Reviews

```bash
python demo/demo.py --model lstm --period P2                # large-data model (default)
python demo/demo.py --model lstm --period P2 --data small   # small-data model
```

Expected output (large-data LSTM trained on P2), saved to `results/demo/demo_lstm_P2_large.csv`:

| Sample review | Predicted sentiment | Negative | Neutral | Positive |
|---|---|---:|---:|---:|
| This movie was absolutely amazing. The acting and storyline were excellent. | positive | 0.0107 | 0.0237 | 0.9655 |
| The movie was okay. Some scenes were interesting, but others were boring. | neutral | 0.1502 | 0.8452 | 0.0046 |
| This was a terrible movie. The plot made no sense and the acting was disappointing. | negative | 0.9920 | 0.0079 | 0.0001 |

Expected output (small-data LSTM trained on P2), saved to `results/demo/demo_lstm_P2_small.csv`:

| Sample review | Predicted sentiment | Negative | Neutral | Positive |
|---|---|---:|---:|---:|
| This movie was absolutely amazing. The acting and storyline were excellent. | positive | 0.3177 | 0.1507 | 0.5316 |
| The movie was okay. Some scenes were interesting, but others were boring. | neutral | 0.1441 | 0.8477 | 0.0082 |
| This was a terrible movie. The plot made no sense and the acting was disappointing. | negative | 0.9288 | 0.0604 | 0.0107 |

The console prints each review with its predicted label and the three class probabilities, e.g.:

```
Model: LSTM
Training period: P2
Data setting: large (15000 reviews per class per period)

Review 1:
This movie was absolutely amazing. The acting and storyline were excellent.
Predicted sentiment: positive
Negative: 0.0107
Neutral:  0.0237
Positive: 0.9655
...
Demo results saved: results/demo/demo_lstm_P2_large.csv
```

The model trained on more data is clearly more confident on the clearly positive and negative reviews.

### Custom Input

```bash
python demo/demo.py --text "The acting was excellent, but the story was predictable."
python demo/demo.py --file my_reviews.txt     # one review per line
```

### Available Options

```bash
python demo/demo.py --help
```

- `--model`: `rnn`, `lstm`, or `gru` (default: `lstm`)
- `--period`: `P1`, `P2`, or `P3` (default: `P3`)
- `--data`: `small` or `large` (default: `large`)
- `--text`: a single custom review
- `--file`: a text file with one review per line (default: `demo/sample_reviews.txt`)

Output file: `results/demo/demo_<model>_<period>_<data>.csv` (overwritten when the same options are run again).

## Acknowledgments

- **Dataset:** [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/), McAuley Lab, University of California San Diego. Hou et al. (2024). *Bridging Language and Items for Retrieval and Recommendation*. [arXiv:2403.03952](https://arxiv.org/abs/2403.03952).
- **Libraries:** [PyTorch](https://pytorch.org/docs/stable/index.html), [scikit-learn](https://scikit-learn.org/stable/), pandas, NumPy, Matplotlib.
- **Course:** EEP 596C.
