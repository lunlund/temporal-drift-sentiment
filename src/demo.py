"""Run sentiment classification using a pretrained model.

Run: python demo/demo.py --model lstm --period P3
(or from the repository root: python -m src.demo --model lstm --period P3)
"""

import argparse
import os

import pandas as pd
import torch

from src import config
from src.dataset import encode_and_pad
from src.model import RecurrentClassifier


SAMPLE_FILE = "demo/sample_reviews.txt"  # one review per line


def load_sample_reviews(path=SAMPLE_FILE):
    """Read the demo input reviews (one per line, blank lines ignored)."""

    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def load_model(model_type, period):
    """Load a pretrained model and its original vocabulary."""

    checkpoint_path = os.path.join(
        config.CHECKPOINT_DIR,
        f"{model_type}_{period}_best.pt"
    )

    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}. "
            "Please download the pretrained checkpoint "
            "or train the model first."
        )

    device = config.DEVICE

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    vocab = checkpoint["vocab"]

    model = RecurrentClassifier(
        vocab_size=len(vocab),
        model_type=model_type
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model, vocab


def predict_sentiment(model, vocab, text):
    """Predict sentiment and return class probabilities."""

    ids, length = encode_and_pad(text, vocab)

    x = torch.tensor(
        [ids],
        dtype=torch.long,
        device=config.DEVICE
    )

    lengths = torch.tensor(
        [length],
        dtype=torch.long
    )

    with torch.no_grad():

        logits = model(x, lengths)

        probabilities = torch.softmax(
            logits, dim=1
        ).squeeze(0).cpu().tolist()

    predicted_idx = int(
        torch.argmax(logits, dim=1).item()
    )

    idx_to_label = {
        idx: label
        for label, idx in config.LABELS.items()
    }

    return {
        "text": text,
        "predicted_label": idx_to_label[predicted_idx],
        "prob_negative": probabilities[
            config.LABELS["negative"]
        ],
        "prob_neutral": probabilities[
            config.LABELS["neutral"]
        ],
        "prob_positive": probabilities[
            config.LABELS["positive"]
        ]
    }


def run_demo(model_type, period, texts):
    """Run inference and save the demonstration results."""

    model, vocab = load_model(
        model_type,
        period
    )

    print("\n" + "=" * 60)
    print("Movie and TV Review Sentiment Classification")
    print("=" * 60)

    print(f"Model: {model_type.upper()}")
    print(f"Training period: {period}")
    print(f"Data setting: {config.DATASET} ({config.PER_CLASS} reviews per class per period)")
    print(f"Device: {config.DEVICE}")

    results = []

    for i, text in enumerate(texts, start=1):

        result = predict_sentiment(
            model,
            vocab,
            text
        )

        results.append({
            "model": model_type,
            "train_period": period,
            **result
        })

        print(f"\nReview {i}:")
        print(text)

        print(
            f"Predicted sentiment: "
            f"{result['predicted_label']}"
        )

        print(
            f"Negative: {result['prob_negative']:.4f}"
        )

        print(
            f"Neutral:  {result['prob_neutral']:.4f}"
        )

        print(
            f"Positive: {result['prob_positive']:.4f}"
        )

    # Demo outputs always go to results/demo/, for both data settings.
    output_dir = os.path.join("results", "demo")
    os.makedirs(output_dir, exist_ok=True)

    output_path = os.path.join(
        output_dir,
        f"demo_{model_type}_{period}_{config.DATASET}.csv"
    )

    pd.DataFrame(results).to_csv(
        output_path,
        index=False
    )

    print(f"\nDemo results saved: {output_path}")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Pretrained sentiment classification demo"
    )

    parser.add_argument(
        "--model",
        choices=config.MODEL_TYPES,
        default="lstm",
        help="Select a pretrained model. Default: lstm."
    )

    parser.add_argument(
        "--period",
        choices=list(config.PERIODS.keys()),
        default="P3",
        help="Select a training period. Default: P3."
    )

    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="Custom review text. Default: reviews in demo/sample_reviews.txt."
    )

    parser.add_argument(
        "--file",
        type=str,
        default=SAMPLE_FILE,
        help=f"Text file with one review per line. Default: {SAMPLE_FILE}."
    )

    parser.add_argument(
        "--data",
        choices=list(config.DATASETS.keys()),
        default=config.DEFAULT_DATASET,
        help="Dataset size: small (500/class) or large (15,000/class). "
             f"Default: {config.DEFAULT_DATASET}."
    )

    args = parser.parse_args()
    config.set_dataset(args.data)

    if args.text is not None and not args.text.strip():
        parser.error("--text must not be empty.")

    texts = (
        [args.text]
        if args.text is not None
        else load_sample_reviews(args.file)
    )

    run_demo(
        args.model,
        args.period,
        texts
    )


if __name__ == "__main__":
    main()
