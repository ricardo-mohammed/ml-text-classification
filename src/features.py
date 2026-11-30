"""Step 2: convert text into TF-IDF features.

Owner: Zeynep
"""

from src import config


def build_tfidf(X_train, X_test, max_features: int = config.MAX_FEATURES):
    """Fit a TF-IDF vectorizer on the training text and transform both sets.

    The vectorizer is fit on ``X_train`` ONLY. The test set is only transformed,
    which prevents data leakage. Use lowercase=True and English stop words.

    Args:
        X_train: Training documents (iterable of strings).
        X_test: Test documents (iterable of strings).
        max_features: Maximum vocabulary size.

    Returns:
        Tuple ``(vectorizer, X_train_tfidf, X_test_tfidf)`` where the two
        matrices are scipy sparse matrices of shape (n_docs, max_features) and
        ``vectorizer`` is the fitted ``TfidfVectorizer`` (needed later to look
        up vocabulary terms and top-weighted words).
    """
    raise NotImplementedError