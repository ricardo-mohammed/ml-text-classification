"""Step 1: load the dataset and create the train/test split.

Owner: Zeynep
"""

import pandas as pd

from src import config


def load_dataset(path: str = config.DATA_PATH) -> pd.DataFrame:
    """Load the labeled text dataset from a CSV file.

    The CSV must contain two columns:
        text  -- the raw document (review, email, etc.)
        label -- integer class, 0 or 1 (1 = positive / the "target" class)

    Args:
        path: Location of the CSV file. Defaults to ``config.DATA_PATH``.

    Returns:
        DataFrame with columns ``text`` and ``label`` (about 2,000 rows).

    Raises:
        FileNotFoundError: If the CSV does not exist at ``path``.
        ValueError: If the required columns are missing.
    """
    raise NotImplementedError


def split_data(df: pd.DataFrame):
    """Split the dataset into training and test sets (75% / 25%).

    The split is stratified on ``label`` so both sets keep the same class
    balance, and it uses ``config.RANDOM_STATE`` so every teammate gets the
    exact same split.

    Args:
        df: DataFrame returned by ``load_dataset``.

    Returns:
        Tuple ``(X_train, X_test, y_train, y_test)`` where X holds the raw text
        (pandas Series) and y holds the integer labels (pandas Series).
    """
    raise NotImplementedError