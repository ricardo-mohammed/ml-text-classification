"""Step 1 (optional part): basic text cleaning.

Owner: Zeynep
"""


def clean_text(text: str) -> str:
    """Clean a single document before vectorizing.

    Typical operations: lowercase, strip extra whitespace, remove punctuation
    and digits. Stop-word removal is handled by ``TfidfVectorizer`` in
    ``features.py``, so do not duplicate it here.

    Args:
        text: One raw document.

    Returns:
        The cleaned document as a string.
    """
    raise NotImplementedError