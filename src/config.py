"""
Project configuration settings.

Author: Zeynep
Group 3 - Machine Learning Final Project
Dataset: NLTK Movie Reviews

This module defines shared settings for data loading,
preprocessing, feature extraction and model training.
"""

from pathlib import Path


# ==========================================
# Dataset Configuration
# ==========================================

DATASET_NAME = "movie_reviews"
EXPECTED_SAMPLES = 2000

CLASS_NAMES = ["Negative", "Positive"]

LABEL_MAPPING = {
    "neg": 0,
    "pos": 1
}


# ==========================================
# Training and Testing Configuration
# ==========================================

RANDOM_STATE = 42
TEST_SIZE = 0.25
TRAIN_SIZE = 1 - TEST_SIZE


# ==========================================
# Text Preprocessing Configuration
# ==========================================

LOWERCASE = True
STOP_WORDS = "english"


# ==========================================
# Feature Extraction Configuration
# ==========================================

MAX_FEATURES = 3000


# ==========================================
# Dimensionality Reduction Configuration
# ==========================================

N_COMPONENTS = 100


# ==========================================
# Project Directory Configuration
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"

DATA_PATH = RAW_DATA_DIR / "movie_reviews.csv"

FIGURES_DIR = PROJECT_ROOT / "figures"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"