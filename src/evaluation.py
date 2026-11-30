"""Metrics and confusion matrix helpers shared by all three models.

Owner: Senay
Build this module first; every other teammate depends on it.
"""

from src import config


def evaluate_model(name: str, model, X_test, y_test, train_time: float = None) -> dict:
    """Predict on the test set and compute all required metrics.

    Metrics are computed for the positive class (label 1). The confusion matrix
    comes from ``sklearn.metrics.confusion_matrix`` with the default layout:
    rows = true label, columns = predicted label, so
    ``cm = [[TN, FP], [FN, TP]]``.

    Args:
        name: Display name, e.g. "Naive Bayes (TF-IDF)".
        model: A fitted classifier with a ``predict`` method.
        X_test: Test features (sparse TF-IDF or dense reduced array).
        y_test: True test labels (0/1).
        train_time: Optional training time in seconds, stored for the
            accuracy-vs-speed discussion.

    Returns:
        Dict with keys: ``name``, ``accuracy``, ``precision``, ``recall``,
        ``f1``, ``cm`` (2x2 numpy array), ``train_time``.
    """
    raise NotImplementedError


def plot_confusion_matrix(cm, title: str, ax=None, class_names=config.CLASS_NAMES):
    """Draw a labeled confusion-matrix heatmap with counts in each cell.

    Requirements from the instructions: use a seaborn or matplotlib heatmap,
    label the x-axis "Predicted Label" and the y-axis "True Label", annotate
    every cell with its count (``annot=True, fmt="d"``).

    Args:
        cm: 2x2 confusion matrix array from ``evaluate_model``.
        title: Plot title, e.g. "Model 2: SVD + Logistic Regression".
        ax: Optional matplotlib Axes to draw on (lets Step 8 place the three
            matrices side by side). If None, create a new figure.
        class_names: Tick labels for the two classes.

    Returns:
        The matplotlib Axes containing the heatmap.
    """
    raise NotImplementedError