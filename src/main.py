"""Unified entry point for the temporal drift experiments.

Run from the repository root: python -m src.main
"""

import argparse
import time

from src import config
from src.utils import check_data
from src.baseline import main as run_baseline
from src.train import train_experiment
from src.evaluate import run_evaluation
from src.visualize import main as run_visualization


def main():
    parser = argparse.ArgumentParser(
        description="Temporal Drift Sentiment Experiment Pipeline"
    )

    parser.add_argument(
        "--stage",
        choices=[
            "all",
            "baseline",
            "train",
            "evaluate",
            "visualize"
        ],
        default="all",
        help="Select an experiment stage. Default: all."
    )

    parser.add_argument(
        "--model",
        choices=config.MODEL_TYPES,
        default=None,
        help="Select a recurrent model for training or evaluation."
    )

    parser.add_argument(
        "--period",
        choices=list(config.PERIODS.keys()),
        default=None,
        help="Select a training period."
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

    if args.model and args.stage not in ["train", "evaluate"]:
        parser.error(
            "--model is only supported for train and evaluate."
        )

    if args.period and args.stage != "train":
        parser.error(
            "--period is only supported for train."
        )

    model_types = (
        [args.model]
        if args.model
        else config.MODEL_TYPES
    )

    periods = (
        [args.period]
        if args.period
        else list(config.PERIODS.keys())
    )

    start_time = time.time()

    print("\n" + "=" * 60)
    print("Temporal Drift Sentiment Classification")
    print("=" * 60)

    print(f"Stage: {args.stage}")
    print(f"Dataset: {args.data} ({config.PER_CLASS} reviews per class per period)")
    print(f"Outputs: {config.RESULTS_DIR}/, {config.CHECKPOINT_DIR}/")
    print(f"Device: {config.DEVICE}")
    print(f"Random seed: {config.SEED}")

    if args.stage != "visualize":
        check_data()

    # Stage 1: TF-IDF + Logistic Regression
    if args.stage in ["all", "baseline"]:

        print("\n[Stage 1] Running baseline experiments")

        run_baseline()

    # Stage 2: Recurrent model training
    if args.stage in ["all", "train"]:

        print("\n[Stage 2] Training recurrent models")

        for model_type in model_types:
            for period in periods:

                train_experiment(
                    model_type,
                    period
                )

    # Stage 3: Cross-period evaluation
    if args.stage in ["all", "evaluate"]:

        print("\n[Stage 3] Running cross-period evaluation")

        for model_type in model_types:

            run_evaluation(model_type)

    # Stage 4: Visualization
    if args.stage in ["all", "visualize"]:

        print("\n[Stage 4] Generating visualizations")

        run_visualization()

    elapsed = time.time() - start_time

    print("\n" + "=" * 60)
    print("Pipeline completed successfully.")
    print(f"Total runtime: {elapsed / 60:.2f} minutes")
    print("=" * 60)


if __name__ == "__main__":
    main()
