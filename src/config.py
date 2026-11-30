"""Shared constants for the whole project.

Owner: Zeynep
Every module imports its settings from here so that all three models use the
same seed, split, and feature sizes. Change a value here, never inside a module.
"""

RANDOM_STATE = 42          # seed used everywhere randomness is involved
TEST_SIZE = 0.25           # 75% train / 25% test
MAX_FEATURES = 3000        # TF-IDF vocabulary size (instructions allow 500-5000)
N_COMPONENTS = 100         # components for BOTH SVD and PCA (fair comparison)

DATA_PATH = "../data/raw/movie_reviews.csv"   # relative to the notebooks/ folder
CLASS_NAMES = ["Negative", "Positive"]        # index 0 -> label 0, index 1 -> label 1
FIGURES_DIR = "../figures"                    # where saved plots go