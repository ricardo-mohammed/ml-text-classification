"""
TF-IDF feature extraction and analysis.

Author: Zeynep
Group 3 - Machine Learning Final Project
Dataset: NLTK Movie Reviews

This module converts movie reviews into numerical
features and analyzes the resulting TF-IDF matrices.
"""

from sklearn.feature_extraction.text import (
    TfidfVectorizer,
    ENGLISH_STOP_WORDS
)

from src import config
from src.preprocessing import clean_text


# ==========================================
# Stop Word Configuration
# ==========================================

def get_stop_words():
    """Preserve meaningful negation words."""

    negation_words = {
        "no", "not", "never", "nor",
        "cannot", "without"
    }

    if config.STOP_WORDS == "english":
        return sorted(ENGLISH_STOP_WORDS - negation_words)

    return config.STOP_WORDS


# ==========================================
# TF-IDF Feature Extraction
# ==========================================

def build_tfidf(X_train, X_test):
    """Generate TF-IDF features for training and testing data."""

    vectorizer = TfidfVectorizer(
        max_features=config.MAX_FEATURES,
        preprocessor=clean_text,
        stop_words=get_stop_words()
    )

    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    return vectorizer, X_train_tfidf, X_test_tfidf


# ==========================================
# Feature Analysis
# ==========================================

def get_feature_info(vectorizer, tfidf_matrix):
    """Analyze vocabulary size and matrix sparsity."""

    n_documents, n_features = tfidf_matrix.shape

    total_elements = n_documents * n_features
    nonzero_elements = tfidf_matrix.nnz

    sparsity = 1 - (nonzero_elements / total_elements)

    return {
        "documents": n_documents,
        "features": n_features,
        "vocabulary_size": len(vectorizer.vocabulary_),
        "nonzero_elements": nonzero_elements,
        "sparsity_percentage": round(sparsity * 100, 2)
    }