"""Step 4: dimensionality reduction with Truncated SVD (Latent Semantic Analysis).

Owner: Ricardo
"""

from src import config


def fit_svd(X_train_tfidf, X_test_tfidf, n_components: int = config.N_COMPONENTS):
    """Reduce TF-IDF features with TruncatedSVD.

    TruncatedSVD works directly on sparse matrices and does NOT center the
    data. Fit on the training matrix only, then transform both matrices.

    Args:
        X_train_tfidf: Sparse TF-IDF matrix for the training set.
        X_test_tfidf: Sparse TF-IDF matrix for the test set.
        n_components: Number of latent components to keep (50-100).

    Returns:
        Tuple ``(svd, Z_train, Z_test)``:
            svd: the fitted ``TruncatedSVD`` (exposes ``explained_variance_ratio_``).
            Z_train: dense array, shape (n_train_docs, n_components).
            Z_test: dense array, shape (n_test_docs, n_components).
    """
    raise NotImplementedError