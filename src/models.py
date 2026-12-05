"""Steps 3, 5, 7: classifiers for the three models.

Owners: Senay (train_naive_bayes), Ricardo (train_logreg)
Each person edits ONLY their own function to avoid merge conflicts.
"""

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

from src import config


def train_naive_bayes(X_train_tfidf, y_train):
    """Train the baseline Multinomial Naive Bayes classifier (Model 1).

    Naive Bayes needs non-negative features, so it can only be used on the
    TF-IDF matrix, not on SVD or PCA output.

    Args:
        X_train_tfidf: Sparse TF-IDF matrix for the training set.
        y_train: Training labels (0/1).

    Returns:
        A fitted ``MultinomialNB`` model.
    """
    return MultinomialNB().fit(X_train_tfidf, y_train)


def train_logreg(Z_train, y_train):
    """Train a Logistic Regression classifier on reduced features.

    Used for BOTH Model 2 (SVD features) and Model 3 (PCA features), using the
    same hyperparameters so the comparison is fair. Use
    ``random_state=config.RANDOM_STATE`` and a ``max_iter`` high enough to
    converge (for example 1000).

    Args:
        Z_train: Dense array of reduced features, shape (n_docs, n_components).
        y_train: Training labels (0/1).

    Returns:
        A fitted ``LogisticRegression`` model.
    """
    # Same hyperparameters for Model 2 (SVD) and Model 3 (PCA), so any
    # performance difference comes from the features, not from the classifier.
    # max_iter=1000 gives the solver enough iterations to converge.
    model = LogisticRegression(max_iter=1000, random_state=config.RANDOM_STATE)
    model.fit(Z_train, y_train)
    return model