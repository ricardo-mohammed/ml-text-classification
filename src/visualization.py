"""Plots for explained variance (Steps 4 and 6) and model comparison (Step 8).

Owners: Ricardo (plot_svd_variance), Juan (plot_explained_variance),
        Senay (plot_confusion_matrices, plot_metrics_comparison)
Each person edits ONLY their own functions.
"""

import matplotlib.pyplot as plt
import numpy as np

from src.evaluation import plot_confusion_matrix


def plot_svd_variance(svd):
    """Plot the explained variance ratio of the SVD components (Step 4).

    Show two views: variance explained by each component (bar or line) and the
    cumulative explained variance. Label both axes and add a title.

    Args:
        svd: Fitted ``TruncatedSVD`` with ``explained_variance_ratio_``.

    Returns:
        The matplotlib Figure.
    """
    ratios = svd.explained_variance_ratio_
    components = np.arange(1, len(ratios) + 1)  # label components 1..k, not 0..k-1
    cumulative = np.cumsum(ratios)              # running total of variance kept

    color = "#0f6b62"  # one hue: both panels show the same quantity (SVD)
    fig, (ax_each, ax_cum) = plt.subplots(1, 2, figsize=(12, 4.5))

    # Left: how much variance each single component explains.
    ax_each.bar(components, ratios, color=color, width=0.8)
    ax_each.set_title("Explained variance per component")
    ax_each.set_xlabel("Component number")
    ax_each.set_ylabel("Explained variance ratio")

    # Right: how much variance the first k components explain together.
    ax_cum.plot(components, cumulative, color=color, linewidth=2)
    ax_cum.set_title("Cumulative explained variance")
    ax_cum.set_xlabel("Number of components")
    ax_cum.set_ylabel("Cumulative explained variance ratio")
    ax_cum.set_ylim(0, 1)
    # Mark the final value directly, so the reader sees the total retained.
    ax_cum.annotate(f"{cumulative[-1]:.1%} with {len(ratios)} components",
                    xy=(components[-1], cumulative[-1]),
                    xytext=(-10, 12), textcoords="offset points",
                    ha="right")

    for ax in (ax_each, ax_cum):
        ax.grid(True, alpha=0.3)       # light grid: helps reading, stays quiet
        ax.set_axisbelow(True)         # keep the grid behind the data
        ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    return fig


def plot_explained_variance(svd, pca):
    """Overlay the cumulative explained variance of SVD and PCA (Step 6).

    Both curves go on one chart so the two techniques can be compared. Include
    a legend, axis labels, and a title. Note that the two are computed on
    different inputs (raw TF-IDF vs. standardized TF-IDF), so mention this in
    the written analysis.

    Args:
        svd: Fitted ``TruncatedSVD``.
        pca: Fitted ``PCA``.

    Returns:
        The matplotlib Figure.
    """
    # Compare the variance kept by the first k components.
    fig, ax = plt.subplots(figsize=(9, 5))
    for reducer, label in (
        (svd, "SVD (TF-IDF)"),
        (pca, "PCA (standardized TF-IDF)"),
    ):
        cumulative = np.cumsum(reducer.explained_variance_ratio_)
        components = np.arange(1, len(cumulative) + 1)
        ax.plot(components, cumulative, linewidth=2, label=label)

    ax.set(
        title="Cumulative explained variance: SVD and PCA",
        xlabel="Number of components",
        ylabel="Cumulative explained variance ratio",
        ylim=(0, 1),
    )
    ax.legend()
    ax.grid(True, alpha=0.3)
    # The curves describe different input scales, not classification scores.
    fig.text(0.5, 0.02, "Different input scales: variance ratios are not directly equivalent.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


def plot_confusion_matrices(results: list):
    """Show the three confusion matrices side by side (Step 8).

    Create a figure with one row and three columns and call
    ``evaluation.plot_confusion_matrix`` on each axis. Titles should name the
    model.

    Args:
        results: List of three dicts returned by ``evaluation.evaluate_model``,
            in order: Naive Bayes, SVD + LR, PCA + LR.

    Returns:
        The matplotlib Figure.
    """
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4), squeeze=False)
    for ax, result in zip(axes[0], results):
        plot_confusion_matrix(result["cm"], result["name"], ax=ax)
    fig.tight_layout()
    return fig


def plot_metrics_comparison(results: list):
    """Grouped bar chart comparing all metrics for the three models (Step 8).

    One group per metric (accuracy, precision, recall, F1), one bar per model.
    Annotate bars with their values and include a legend. Optionally print a
    table that also shows each model's training time.

    Args:
        results: List of dicts returned by ``evaluation.evaluate_model``.

    Returns:
        The matplotlib Figure.
    """
    metrics = ("accuracy", "precision", "recall", "f1")
    positions = np.arange(len(metrics))
    bar_width = 0.8 / len(results)
    fig, ax = plt.subplots(figsize=(11, 5))
    for index, result in enumerate(results):
        offset = (index - (len(results) - 1) / 2) * bar_width
        values = [result[metric] for metric in metrics]
        bars = ax.bar(positions + offset, values, bar_width, label=result["name"])
        ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.set_xticks(positions, ["Accuracy", "Precision", "Recall", "F1"])
    ax.set(ylabel="Score", ylim=(0, 1.12), title="Model performance on the test set")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=len(results))
    fig.tight_layout()
    return fig
