"""Step 6: dimensionality reduction with PCA.

"""

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src import config


def fit_pca(X_train_tfidf, X_test_tfidf, n_components: int = config.N_COMPONENTS):
    """Standardize the TF-IDF features, then reduce them with PCA.

    Use dense input for this standardized PCA pipeline: convert with
    ``.toarray()`` first (fine at ~1,500 x 3,000). Then:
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
    # Convert sparse TF-IDF matrices to dense arrays for standardization.
    X_train_dense = X_train_tfidf.toarray()
    X_test_dense = X_test_tfidf.toarray()

    # Learn the mean and scale from training data only.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_dense)
    X_test_scaled = scaler.transform(X_test_dense)

    # Learn the components from training data and reuse them for testing.
    pca = PCA(n_components=n_components, random_state=config.RANDOM_STATE)
    Z_train = pca.fit_transform(X_train_scaled)
    Z_test = pca.transform(X_test_scaled)

    return scaler, pca, Z_train, Z_test