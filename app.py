"""Compare three fitted movie review sentiment models in Streamlit."""

import pickle

import joblib
import streamlit as st

from src.app_models import MODEL_PATH, analyze_review


@st.cache_resource
def load_models(path, modified_at):
    """Reuse the fitted components until the saved bundle is replaced."""
    return joblib.load(path)


st.set_page_config(page_title="Movie Review Sentiment")
st.title("Movie Review Sentiment")
st.write("Enter one review to compare the sentiment predicted by all three models.")

if not MODEL_PATH.is_file():
    st.info("From the project folder, run `python -m src.train_app_models` to prepare the models.")
    st.stop()

with st.form("review_form"):
    review = st.text_area("Movie review", placeholder="The acting was excellent and the story kept me interested.")
    submitted = st.form_submit_button("Compare predictions", type="primary")

if submitted:
    if not review.strip():
        st.warning("Enter a movie review to compare predictions.")
        st.stop()

    status = st.empty()
    status.info("Comparing predictions…")
    try:
        bundle = load_models(MODEL_PATH, MODEL_PATH.stat().st_mtime_ns)
        terms, predictions = analyze_review(bundle, review)
    except (OSError, EOFError, ImportError, ValueError, pickle.UnpicklingError):
        status.error("Could not load or use the models. Run `python -m src.train_app_models` in this Python environment.")
        st.stop()

    if not terms:
        status.warning("The review contains no known vocabulary terms. Try adding a few more details.")
        st.stop()

    status.success("Comparison complete.")
    st.subheader("Words kept by TF-IDF")
    st.write(", ".join(terms))

    st.subheader("Predicted sentiments")
    columns = st.columns(len(predictions))
    for column, (model_name, result) in zip(columns, predictions.items()):
        scores = result["scores"]
        column.markdown(f"**{model_name}**")
        column.write(f"**{result['sentiment']}**")
        column.caption(f"Positive {scores['Positive']:.1%} · Negative {scores['Negative']:.1%}")
