"""
Text preprocessing and normalization.

Author: Zeynep
Group 3 - Machine Learning Final Project
Dataset: NLTK Movie Reviews

This module prepares raw movie reviews for feature
extraction by removing unnecessary textual noise
and preserving meaningful sentiment information.
"""

import re

from src import config


# ==========================================
# Text Cleaning
# ==========================================

def clean_text(text: str) -> str:
    """Clean and normalize movie review text."""

    if not isinstance(text, str):
        raise TypeError("Review text must be a string.")

    # Convert text to lowercase
    if config.LOWERCASE:
        text = text.lower()

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # Normalize apostrophes and contractions
    text = text.replace("’", "'")
    text = re.sub(r"\b(can|won)'t\b",
                  lambda match: "cannot" if match.group(1) == "can"
                  else "will not", text, flags=re.IGNORECASE)
    text = re.sub(r"n't\b", " not", text, flags=re.IGNORECASE)

    # Remove punctuation and special characters
    text = re.sub(r"[^a-zA-Z\s]", " ", text)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text
