"""Plots for explained variance (Steps 4 and 6) and model comparison (Step 8).

Owners: Ricardo (plot_svd_variance), Juan (plot_explained_variance),
        Senay (plot_confusion_matrices, plot_metrics_comparison)
Each person edits ONLY their own functions.
"""


def plot_svd_variance(svd):
    """Plot the explained variance ratio of the SVD components (Step 4).

    Show two views: variance explained by each component (bar or line) and the
    cumulative explained variance. Label both axes and add a title.

    Args:
        svd: Fitted ``TruncatedSVD`` with ``explained_variance_ratio_``.

    Returns:
        The matplotlib Figure.
    """
    raise NotImplementedError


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
    raise NotImplementedError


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
    raise NotImplementedError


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
    raise NotImplementedError