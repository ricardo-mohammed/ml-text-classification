"""Train and export the app models using the same functions as the notebook."""

from src.app_models import save_app_models
from src.data_loader import load_dataset, split_data
from src.features import build_tfidf
from src.models import train_logreg, train_naive_bayes
from src.reduction_pca import fit_pca
from src.reduction_svd import fit_svd


def main():
    X_train, X_test, y_train, _ = split_data(load_dataset())
    vectorizer, X_train_tfidf, X_test_tfidf = build_tfidf(X_train, X_test)

    nb_model = train_naive_bayes(X_train_tfidf, y_train)

    svd, Z_train_svd, _ = fit_svd(X_train_tfidf, X_test_tfidf)
    svd_model = train_logreg(Z_train_svd, y_train)

    scaler, pca, Z_train_pca, _ = fit_pca(X_train_tfidf, X_test_tfidf)
    pca_model = train_logreg(Z_train_pca, y_train)

    path = save_app_models(vectorizer, nb_model, svd, svd_model, scaler, pca, pca_model)
    print(f"Saved all three models to {path}")


if __name__ == "__main__":
    main()
