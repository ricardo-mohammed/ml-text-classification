# Text Classification with Dimensionality Reduction

Machine Learning Programming, Final Project (Group 3)

## Group 3

|        Name         | Student ID |
| :-----------------: | :--------: |
|  Ricardo Mohammed   |  7500382   |
| Senay Teweldebrhan  |  9120588   |
|   Zeynep Ozdemir    |  9045142   |
| Juan Camilo Chirivi |  9115141   |

##

We classify movie reviews as positive or negative and compare three models to see
how dimensionality reduction affects text classification.

| Model   | Features                                 | Algorithm           | Purpose                            |
| ------- | ---------------------------------------- | ------------------- | ---------------------------------- |
| Model 1 | TF-IDF                                   | Naive Bayes         | Baseline with sparse features      |
| Model 2 | TF-IDF reduced with Truncated SVD        | Logistic Regression | Dense features, semantic structure |
| Model 3 | TF-IDF standardized and reduced with PCA | Logistic Regression | Compare reduction methods          |

The main deliverable is the notebook `notebooks/nlp_final.ipynb`. The reusable code
lives in `src/`, and the notebook imports it.

## Dataset

NLTK Movie Reviews: 2,000 reviews, evenly split between positive (1) and negative (0).
The data is already included as `data/raw/movie_reviews.csv`. It is split 75% / 25%
into 1,500 training and 500 test reviews, stratified by label, with random seed 42.

## How to run

You need Python 3.12 or newer and Git. The team developed on Python 3.12 and has also run the project on 3.14.

**1. Get the code and create a virtual environment**

```bash
git clone https://github.com/ricardo-mohammed/ml-text-classification.git
cd ml-text-classification
python -m venv .venv
```

**2. Activate the environment**

| Shell              | Command                         |
| ------------------ | ------------------------------- |
| macOS / Linux      | `source .venv/bin/activate`     |
| Windows Git Bash   | `source .venv/Scripts/activate` |
| Windows PowerShell | `.venv\Scripts\Activate.ps1`    |

**3. Install the packages**

```bash
pip install -r requirements.txt
```

**4. Run the notebook**

1. Open `notebooks/nlp_final.ipynb` in VS Code (or Jupyter).
2. Select the `.venv` environment as the kernel.
3. Choose **Restart Kernel**, then **Run All**.

The notebook runs from top to bottom with no other setup. It finds the project files
on its own, whether it is started from the repository root or the `notebooks/` folder.

The CSV is already in the repository. Only if it is deleted does the code regenerate
it from NLTK, which needs `python -c "import nltk; nltk.download('movie_reviews')"` first.

## Project structure

```
.
├── README.md
├── requirements.txt            # packages for the notebook
├── data/raw/movie_reviews.csv  # the dataset
├── figures/                    # plots saved by the notebook
├── notebooks/
│   └── nlp_final.ipynb         # the final notebook: code, results, analysis
└── src/
    ├── config.py               # shared settings: seed, split, feature sizes
    ├── data_loader.py          # load the CSV, stratified train/test split
    ├── preprocessing.py        # text cleaning
    ├── features.py             # TF-IDF features
    ├── reduction_svd.py        # Truncated SVD (Step 4)
    ├── reduction_pca.py        # standardization + PCA (Step 6)
    ├── models.py               # Naive Bayes and Logistic Regression
    ├── evaluation.py           # metrics and confusion-matrix heatmaps
    └── visualization.py        # variance plots and model comparison charts
```

The optional demo adds `app.py`, `APP_GUIDE.md`, `requirements-app.txt`,
`src/app_models.py`, and `src/train_app_models.py`.

## Who did what

| Member  | Work                                                                             |
| ------- | -------------------------------------------------------------------------------- |
| Zeynep  | Data loading, exploration, preprocessing, TF-IDF features (Steps 1–2)            |
| Senay   | Naive Bayes baseline, evaluation helpers, three-model comparison (Steps 3 and 8) |
| Ricardo | Truncated SVD and Logistic Regression (Steps 4–5), notebook assembly, README     |
| Juan    | PCA and Logistic Regression (Steps 6–7)                                          |

## Results

Test-set results (500 reviews, seed 42). The notebook has the full analysis,
confusion matrices, and discussion.

| Model                              | Accuracy |
| ---------------------------------- | -------- |
| Model 1: TF-IDF + Naive Bayes      | 79.0%    |
| Model 2: SVD + Logistic Regression | 80.0%    |
| Model 3: PCA + Logistic Regression | 84.0%    |

Results can differ slightly across package versions. The notebook output is the
authoritative record.

## Optional: Streamlit demo

A small app lets you type a review and see what each of the three models predicts.
It is an extra and is not needed to run the notebook. See `APP_GUIDE.md` for the
steps (install `requirements-app.txt`, then train and launch from the repository root).
