"""
Data loading and preparation.

Author: Zeynep
Group 3 - Machine Learning Final Project
Dataset: NLTK Movie Reviews

This module handles dataset extraction, validation,
CSV storage, and stratified train-test splitting.
"""

import pandas as pd

from sklearn.model_selection import train_test_split
from src import config


# ==========================================
# Dataset Extraction
# ==========================================

def export_dataset():
    """Extract movie reviews and save them as a CSV file."""
    from nltk.corpus import movie_reviews

    records = []

    for category, label in config.LABEL_MAPPING.items():
        for file_id in movie_reviews.fileids(category):
            records.append({
                "text": movie_reviews.raw(file_id),
                "label": label
            })

    df = pd.DataFrame(records)

    validate_dataset(df)

    config.RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.DATA_PATH, index=False, encoding="utf-8")

    return df


# ==========================================
# Dataset Validation
# ==========================================

def validate_dataset(df):
    """Validate the dataset structure and content."""

    required_columns = {"text", "label"}

    if not required_columns.issubset(df.columns):
        raise ValueError("Dataset must contain text and label columns.")

    if len(df) != config.EXPECTED_SAMPLES:
        raise ValueError("Unexpected number of movie reviews.")

    if df[["text", "label"]].isnull().any().any():
        raise ValueError("Dataset contains missing values.")

    if not df["label"].isin(config.LABEL_MAPPING.values()).all():
        raise ValueError("Dataset contains invalid sentiment labels.")

    if df["text"].str.strip().eq("").any():
        raise ValueError("Dataset contains empty reviews.")

    class_counts = df["label"].value_counts()
    expected_count = config.EXPECTED_SAMPLES // len(config.CLASS_NAMES)

    for label in config.LABEL_MAPPING.values():
        if class_counts.get(label, 0) != expected_count:
            raise ValueError("Unexpected class distribution.")


# ==========================================
# Dataset Loading
# ==========================================

def load_dataset():
    """Load the saved dataset or export it if unavailable."""

    if config.DATA_PATH.exists():
        df = pd.read_csv(config.DATA_PATH)
    else:
        df = export_dataset()

    validate_dataset(df)

    return df


# ==========================================
# Train-Test Split
# ==========================================

def split_data(df):
    """Split the dataset while preserving the class distribution."""

    X = df["text"]
    y = df["label"]

    return train_test_split(
        X,
        y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y
    )
