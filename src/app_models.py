"""Package fitted model components for the Streamlit app."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src import config


MODEL_PATH = config.PROJECT_ROOT / "artifacts" / "sentiment_models.joblib"


def to_dense(matrix):
    """Convert the sparse TF-IDF matrix before applying the PCA scaler."""
    return matrix.toarray()


def save_app_models(vectorizer, nb_model, svd, svd_model, scaler, pca, pca_model):
    """Save the shared fitted vectorizer and the three fitted model pipelines."""
    models = {
        "Naive Bayes": nb_model,
        "SVD + Logistic Regression": Pipeline([
            ("svd", svd),
            ("classifier", svd_model),
        ]),
        "PCA + Logistic Regression": Pipeline([
            ("dense", FunctionTransformer(to_dense)),
            ("scaler", scaler),
            ("pca", pca),
            ("classifier", pca_model),
        ]),
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=MODEL_PATH.parent, suffix=".tmp", delete=False) as file:
        pending_path = Path(file.name)
    try:
        joblib.dump({"vectorizer": vectorizer, "models": models}, pending_path)
        pending_path.replace(MODEL_PATH)
    finally:
        pending_path.unlink(missing_ok=True)
    return MODEL_PATH


def analyze_review(bundle, review):
    """Return the retained TF-IDF terms and each model's sentiment scores."""
    vectorizer = bundle["vectorizer"]
    features = vectorizer.transform([review])
    if features.nnz == 0:
        return [], {}

    terms = sorted(vectorizer.get_feature_names_out()[features.indices].tolist())
    results = {}
    for name, model in bundle["models"].items():
        probabilities = model.predict_proba(features)[0]
        scores = {
            config.CLASS_NAMES[int(label)]: float(probability)
            for label, probability in zip(model.classes_, probabilities)
        }
        sentiment = config.CLASS_NAMES[int(model.classes_[probabilities.argmax()])]
        results[name] = {"sentiment": sentiment, "scores": scores}
    return terms, results
