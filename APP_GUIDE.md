# Movie Review Sentiment App

The Streamlit app compares Naive Bayes, SVD + Logistic Regression, and PCA +
Logistic Regression on the same review. It uses the project's fitted TF-IDF
vectorizer, which includes Zeynep's text cleaning and stop-word settings.
The PCA model applies dense conversion, standardization, and PCA before
classifying the review.

## Run from the repository root

Use the same Python environment for all three commands. The project CSV
should be at `data/raw/movie_reviews.csv`, where it is in the project ZIP.

```powershell
python -m pip install -r requirements-app.txt
python -m src.train_app_models
python -m streamlit run app.py
```

The second command trains all three models using the notebook's shared
functions and stratified training split, then saves their fitted components
to `artifacts/sentiment_models.joblib`. The app loads this bundle when you
submit a review. Retrain after changing the data or model configuration.
If the CSV is missing and needs to be regenerated, the team's dataset export
also requires the NLTK package and its Movie Reviews corpus.

For a quick demo, try **“The acting was excellent and the story kept me
interested.”** Then try **“The acting was somewhat not good.”** Compare how
the three models interpret the same review.

## Export the exact fitted models from the notebook

To reuse the fitted objects from the final notebook session, run this cell
after all three models have been trained. Export from the same notebook run
you plan to present if you want the app to use those exact fits. Refit results
can vary across package versions. You can then launch Streamlit
directly with the same environment.

```python
from src.app_models import save_app_models

save_app_models(vectorizer, nb_model, svd, svd_model, scaler, pca, pca_model)
```

Keep the generated bundle out of Git. Load only bundles created by your own
project, and generate and load them with compatible package versions.
