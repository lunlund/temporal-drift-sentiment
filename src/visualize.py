"""Visualize temporal drift and ground-truth probability results."""

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src import config


PERIODS = list(config.PERIODS.keys())

MODELS = ["baseline", "rnn", "lstm", "gru"]

MODEL_NAMES = {
    "baseline": "TF-IDF + LR",
    "rnn": "Vanilla RNN",
    "lstm": "LSTM",
    "gru": "GRU"
}

MODEL_COLORS = {
    "baseline": "gray",
    "rnn": "tab:blue",
    "lstm": "tab:orange",
    "gru": "tab:green"
}

PERIOD_COLORS = {
    "P1": "tab:blue",
    "P2": "tab:orange",
    "P3": "tab:green"
}

FIGURE_DIR = os.path.join(config.RESULTS_DIR, "figures")


def save_figure(fig, filename):
    """Save a figure and release its memory."""

    os.makedirs(FIGURE_DIR, exist_ok=True)

    path = os.path.join(FIGURE_DIR, filename)

    fig.savefig(path, dpi=300, bbox_inches="tight")

    plt.close(fig)

    print(f"Figure saved: {path}")


def load_f1_matrix(model_type):
    """Load the cross-period Macro-F1 matrix."""

    if model_type == "baseline":
        filename = "baseline_f1.csv"
    else:
        filename = f"{model_type}_macro_f1_matrix.csv"

    path = os.path.join(config.RESULTS_DIR, filename)

    matrix = pd.read_csv(path, index_col=0)

    return matrix.loc[PERIODS, PERIODS]

def plot_f1_heatmaps():
    """Compare cross-period Macro-F1 matrices across all models."""

    fig, axes = plt.subplots(
        2, 2,
        figsize=(10, 8),
        constrained_layout=True
    )

    for ax, model_type in zip(axes.flat, MODELS):

        matrix = load_f1_matrix(model_type)

        im = ax.imshow(
            matrix.values,
            cmap="Blues",
            vmin=0,
            vmax=1
        )

        ax.set_xticks(range(len(PERIODS)))
        ax.set_yticks(range(len(PERIODS)))

        ax.set_xticklabels(PERIODS)
        ax.set_yticklabels(PERIODS)

        ax.set_xlabel("Test Period")
        ax.set_ylabel("Training Period")

        ax.set_title(MODEL_NAMES[model_type])

        for i in range(len(PERIODS)):
            for j in range(len(PERIODS)):

                value = matrix.iloc[i, j]

                ax.text(
                    j, i,
                    f"{value:.3f}",
                    ha="center",
                    va="center",
                    color="white" if value > 0.5 else "black"
                )

    fig.colorbar(
        im,
        ax=axes.ravel().tolist(),
        label="Macro-F1",
        shrink=0.8
    )

    fig.suptitle("Cross-Period Sentiment Classification")

    save_figure(fig, "01_macro_f1_heatmaps.png")


def plot_forward_performance():
    """Show performance as test periods move forward in time."""

    fig, axes = plt.subplots(
        1, 2,
        figsize=(10, 4.5),
        sharex=True,
        sharey=True
    )

    for i, train_period in enumerate(PERIODS[:-1]):

        ax = axes[i]

        test_periods = PERIODS[i:]

        for model_type in MODELS:

            matrix = load_f1_matrix(model_type)

            scores = matrix.loc[train_period, test_periods]

            ax.plot(
                np.arange(i, len(PERIODS)),
                scores.values,
                marker="o",
                linewidth=2,
                color=MODEL_COLORS[model_type],
                label=MODEL_NAMES[model_type]
            )

        ax.set_xticks(range(len(PERIODS)))
        ax.set_xticklabels(PERIODS)
        ax.set_xlim(-0.1, len(PERIODS) - 0.9)

        ax.set_title(f"Trained on {train_period}")
        ax.set_xlabel("Test Period")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)

    axes[0].set_ylabel("Macro-F1")

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=9
    )

    fig.suptitle("Forward Temporal Performance")

    fig.tight_layout(rect=[0, 0.08, 1, 0.94])

    save_figure(fig, "02_forward_performance.png")


def plot_temporal_drop():
    """Compare forward temporal performance drops."""

    pairs = [
        ("P1", "P2"),
        ("P1", "P3"),
        ("P2", "P3")
    ]

    x = np.arange(len(pairs))
    width = 0.18

    fig, ax = plt.subplots(figsize=(9, 5.5))

    for k, model_type in enumerate(MODELS):

        matrix = load_f1_matrix(model_type)

        drops = [
            matrix.loc[train_p, train_p]
            - matrix.loc[train_p, test_p]
            for train_p, test_p in pairs
        ]

        ax.bar(
            x + (k - 1.5) * width,
            drops,
            width=width,
            color=MODEL_COLORS[model_type],
            label=MODEL_NAMES[model_type]
        )

    ax.axhline(0, color="black", linewidth=0.8)

    ax.set_xticks(x)

    ax.set_xticklabels([
        f"{train_p} → {test_p}"
        for train_p, test_p in pairs
    ])

    ax.set_ylabel("Macro-F1 Drop")
    ax.set_xlabel("Training → Test Period")

    fig.suptitle("Forward Temporal Performance Drop")

    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=4,
        frameon=False,
        fontsize=9
    )

    ax.grid(axis="y", alpha=0.3)

    fig.text(
        0.5, 0.02,
        "Positive: performance degradation | "
        "Negative: performance improvement",
        ha="center",
        fontsize=9,
        color="dimgray"
    )

    fig.tight_layout(rect=[0, 0.07, 1, 0.92])

    save_figure(fig, "03_temporal_drop.png")


def plot_retraining_gap():
    """Compare the benefits of retraining on target-period data."""

    pairs = [
        ("P1", "P2"),
        ("P1", "P3"),
        ("P2", "P3")
    ]

    x = np.arange(len(pairs))
    width = 0.18

    fig, ax = plt.subplots(figsize=(9, 5.5))

    for k, model_type in enumerate(MODELS):

        matrix = load_f1_matrix(model_type)

        gaps = [
            matrix.loc[test_p, test_p]
            - matrix.loc[train_p, test_p]
            for train_p, test_p in pairs
        ]

        ax.bar(
            x + (k - 1.5) * width,
            gaps,
            width=width,
            color=MODEL_COLORS[model_type],
            label=MODEL_NAMES[model_type]
        )

    ax.axhline(0, color="black", linewidth=0.8)

    ax.set_xticks(x)

    ax.set_xticklabels([
        f"{train_p} → {test_p}"
        for train_p, test_p in pairs
    ])

    ax.set_ylabel("Macro-F1 Gain from Retraining")
    ax.set_xlabel("Earlier Training → Target Period")

    fig.suptitle("Retraining Gap")

    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=4,
        frameon=False,
        fontsize=9
    )

    ax.grid(axis="y", alpha=0.3)

    fig.text(
        0.5, 0.02,
        "Positive: retraining improves performance | "
        "Negative: earlier model performs better",
        ha="center",
        fontsize=9,
        color="dimgray"
    )

    fig.tight_layout(rect=[0, 0.07, 1, 0.92])

    save_figure(fig, "04_retraining_gap.png")


def plot_probability_distributions():
    """Compare ground-truth probability distributions across periods."""

    neural_models = ["rnn", "lstm", "gru"]

    fig, axes = plt.subplots(
        3, 3,
        figsize=(13, 10.5),
        sharex=True,
        sharey=True
    )

    bins = np.linspace(0, 1, 21)

    for j, model_type in enumerate(neural_models):

        path = os.path.join(
            config.RESULTS_DIR,
            f"{model_type}_predictions.csv"
        )

        df = pd.read_csv(path)

        for i, train_period in enumerate(PERIODS):

            ax = axes[i, j]

            for test_period in PERIODS:

                probs = df.loc[
                    (df["train_period"] == train_period)
                    & (df["test_period"] == test_period),
                    "ground_truth_prob"
                ]

                ax.hist(
                    probs,
                    bins=bins,
                    density=True,
                    histtype="step",
                    linewidth=1.8,
                    color=PERIOD_COLORS[test_period],
                    label=f"Test {test_period}"
                )

            ax.axvline(
                1 / config.NUM_CLASSES,
                color="gray",
                linestyle="--",
                linewidth=1,
                alpha=0.7,
                label="Uniform prediction (1/3)"
            )

            ax.set_xlim(0, 1)

            ax.set_title(
                f"{MODEL_NAMES[model_type]} | Train {train_period}"
            )

            ax.grid(alpha=0.2)

            if j == 0:
                ax.set_ylabel("Probability Density")

            if i == 2:
                ax.set_xlabel("Probability Assigned to True Label")

    handles, labels = axes[0, 0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=10
    )

    fig.suptitle(
        "Ground-truth Probability Distributions Across Time"
    )

    fig.tight_layout(rect=[0, 0.05, 1, 0.95])

    save_figure(fig, "05_probability_distributions.png")


def plot_mean_probability_heatmaps():
    """Compare mean ground-truth probabilities across models."""

    fig, axes = plt.subplots(
        2, 2,
        figsize=(10, 8),
        constrained_layout=True
    )

    for ax, model_type in zip(axes.flat, MODELS):

        path = os.path.join(
            config.RESULTS_DIR,
            f"{model_type}_probability_summary.csv"
        )

        df = pd.read_csv(path)

        matrix = df.pivot(
            index="train_period",
            columns="test_period",
            values="mean"
        )

        matrix = matrix.loc[PERIODS, PERIODS]

        im = ax.imshow(
            matrix.values,
            cmap="Blues",
            vmin=0,
            vmax=1
        )

        ax.set_xticks(range(len(PERIODS)))
        ax.set_yticks(range(len(PERIODS)))

        ax.set_xticklabels(PERIODS)
        ax.set_yticklabels(PERIODS)

        ax.set_xlabel("Test Period")
        ax.set_ylabel("Training Period")

        ax.set_title(MODEL_NAMES[model_type])

        for i in range(len(PERIODS)):
            for j in range(len(PERIODS)):

                value = matrix.iloc[i, j]

                ax.text(
                    j, i,
                    f"{value:.3f}",
                    ha="center",
                    va="center",
                    color="white" if value > 0.5 else "black"
                )

    fig.colorbar(
        im,
        ax=axes.ravel().tolist(),
        label="Mean Ground-truth Probability",
        shrink=0.8
    )

    fig.suptitle("Mean Ground-truth Probability Across Time")

    save_figure(fig, "06_mean_probability_heatmaps.png")


def plot_training_curves():
    """Visualize training and validation metrics for all experiments."""

    neural_models = ["rnn", "lstm", "gru"]

    metrics = [
        (
            "train_loss",
            "val_loss",
            "Loss",
            "Training and Validation Loss",
            "07a_training_loss.png"
        ),
        (
            "train_macro_f1",
            "val_macro_f1",
            "Macro-F1",
            "Training and Validation Macro-F1",
            "07b_training_f1.png"
        )
    ]

    for train_col, val_col, ylabel, title, filename in metrics:

        fig, axes = plt.subplots(
            3, 3,
            figsize=(13, 10.5),
            sharex=True,
            sharey=True
        )

        for j, model_type in enumerate(neural_models):

            for i, period in enumerate(PERIODS):

                ax = axes[i, j]

                path = os.path.join(
                    config.LOG_DIR,
                    f"{model_type}_{period}_training.csv"
                )

                df = pd.read_csv(path)

                ax.plot(
                    df["epoch"],
                    df[train_col],
                    marker="o",
                    markersize=3,
                    linewidth=1.5,
                    color="tab:blue",
                    label="Training"
                )

                ax.plot(
                    df["epoch"],
                    df[val_col],
                    marker="s",
                    markersize=3,
                    linewidth=1.5,
                    color="tab:orange",
                    label="Validation"
                )

                best_epoch = df.loc[
                    df["val_macro_f1"].idxmax(),
                    "epoch"
                ]

                ax.axvline(
                    best_epoch,
                    color="gray",
                    linestyle="--",
                    linewidth=1,
                    alpha=0.7,
                    label="Best validation F1 epoch"
                )

                ax.set_title(
                    f"{MODEL_NAMES[model_type]} | Train {period}"
                )

                ax.set_xticks(df["epoch"])
                ax.grid(alpha=0.3)

                if ylabel == "Macro-F1":
                    ax.set_ylim(0, 1)

                if j == 0:
                    ax.set_ylabel(ylabel)

                if i == 2:
                    ax.set_xlabel("Epoch")

        handles, labels = axes[0, 0].get_legend_handles_labels()

        fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=3,
            frameon=False,
            fontsize=10
        )

        fig.suptitle(title)

        fig.tight_layout(rect=[0, 0.05, 1, 0.95])

        save_figure(fig, filename)


def main():
    """Generate all experiment visualizations."""

    print("\n" + "=" * 60)
    print("Generating Experiment Visualizations")
    print("=" * 60)

    plot_f1_heatmaps()
    plot_forward_performance()
    plot_temporal_drop()
    plot_retraining_gap()
    plot_probability_distributions()
    plot_mean_probability_heatmaps()
    plot_training_curves()

    print("\nAll visualizations completed successfully.")


if __name__ == "__main__":
    main()
