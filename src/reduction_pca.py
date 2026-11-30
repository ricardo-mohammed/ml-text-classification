"""Step 6: dimensionality reduction with PCA.

Owner: Juan
"""

from src import config


def fit_pca(X_train_tfidf, X_test_tfidf, n_components: int = config.N_COMPONENTS):
    """Standardize the TF-IDF features, then reduce them with PCA.

    sklearn's PCA does not accept sparse input, so convert with ``.toarray()``
    first (fine at ~1,500 x 3,000). Then:
        1. Fit ``StandardScaler`` on the training matrix, transform both.
        2. Fit ``PCA`` on the scaled training matrix, transform both.
    Fit on the training set only; the test set is only transformed.

    Args:
        X_train_tfidf: Sparse TF-IDF matrix for the training set.
        X_test_tfidf: Sparse TF-IDF matrix for the test set.
        n_components: Number of principal components (same as SVD).

    Returns:
        Tuple ``(scaler, pca, Z_train, Z_test)``:
            scaler: the fitted ``StandardScaler``.
            pca: the fitted ``PCA`` (exposes ``explained_variance_ratio_``).
            Z_train: dense array, shape (n_train_docs, n_components).
            Z_test: dense array, shape (n_test_docs, n_components).
    """
    raise NotImplementedError