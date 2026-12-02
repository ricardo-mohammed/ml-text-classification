"""Step 4: dimensionality reduction with Truncated SVD (Latent Semantic Analysis).

Owner: Ricardo
"""

from sklearn.decomposition import TruncatedSVD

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
    # TruncatedSVD (unlike PCA) never centers the data, so it accepts the sparse
    # TF-IDF matrix directly and we never have to densify it.
    svd = TruncatedSVD(n_components=n_components, random_state=config.RANDOM_STATE)

    # Fit on the TRAINING matrix only: the components (the "topics") must be
    # learned without seeing the test set, otherwise test information leaks in.
    Z_train = svd.fit_transform(X_train_tfidf)

    # The test set is only projected onto the components learned from training.
    Z_test = svd.transform(X_test_tfidf)

    return svd, Z_train, Z_test