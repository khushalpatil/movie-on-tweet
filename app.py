"""
app.py
Interactive Streamlit UI for the movie review sentiment analysis system.

Run with:
    streamlit run ui/app.py
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

from preprocessing import clean_tweet
from model import SentimentClassifier
from rating_aggregator import aggregate_sentiment_to_rating, benchmark_processing_time

st.set_page_config(
    page_title="Movie Review Sentiment Analyzer",
    page_icon="🎬",
    layout="wide",
)

# ---- Custom styling: a film-reel inspired palette instead of default Streamlit theme ----
st.markdown(
    """
    <style>
    .stApp { background-color: #14110F; color: #F2EBDD; }
    .main-title { font-size: 2.4rem; font-weight: 800; color: #F2EBDD;
                  letter-spacing: -0.02em; margin-bottom: 0; }
    .subtitle { color: #B9AE9C; font-size: 1.05rem; margin-top: 0.2rem; }
    .rating-badge { font-size: 3.2rem; font-weight: 800; color: #E0A458; }
    .metric-card { background-color: #1F1B17; border: 1px solid #332C24;
                   border-radius: 10px; padding: 1rem 1.2rem; }
    div[data-testid="stMetricValue"] { color: #E0A458; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    try:
        return SentimentClassifier.load()
    except FileNotFoundError:
        return None


def classify_texts(model, texts):
    cleaned = [clean_tweet(t) for t in texts]
    return model.predict(cleaned)


def render_header():
    st.markdown('<p class="main-title">🎬 Movie Review Sentiment Analyzer</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="subtitle">Classify movie-related tweets as positive, negative, '
        'or neutral, and aggregate them into an overall rating.</p>',
        unsafe_allow_html=True,
    )
    st.divider()


def render_single_review_panel(model):
    st.subheader("Analyze a single review")
    text = st.text_area(
        "Paste a tweet or review snippet",
        placeholder="e.g. \"Just watched the new sci-fi movie, absolutely loved the visuals!\"",
        height=100,
    )
    if st.button("Analyze sentiment", type="primary"):
        if not text.strip():
            st.warning("Enter some text first.")
        else:
            result = classify_texts(model, [text])[0]
            color = {"positive": "#5FAD56", "negative": "#D7263D", "neutral": "#B9AE9C"}[result["label"]]
            st.markdown(
                f"**Predicted sentiment:** "
                f"<span style='color:{color}; font-weight:700; text-transform:uppercase'>{result['label']}</span> "
                f"&nbsp; (confidence: {result['confidence']:.0%})",
                unsafe_allow_html=True,
            )


def render_batch_panel(model):
    st.subheader("Analyze a batch of reviews")
    st.caption("Upload a CSV with a 'text' column, or paste one review per line below.")

    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    manual_input = st.text_area("Or paste reviews (one per line)", height=140)

    texts = []
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        if "text" in df.columns:
            texts = df["text"].dropna().astype(str).tolist()
        else:
            st.error("CSV must contain a 'text' column.")
    elif manual_input.strip():
        texts = [line.strip() for line in manual_input.splitlines() if line.strip()]

    if st.button("Run batch analysis", type="primary") and texts:
        with st.spinner(f"Classifying {len(texts)} reviews..."):
            predictions = classify_texts(model, texts)
            rating_summary = aggregate_sentiment_to_rating(predictions)
            timing = benchmark_processing_time(lambda t: classify_texts(model, t), texts)

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Overall rating", f"{rating_summary['overall_rating']} / 5 ⭐")
        with col2:
            st.metric("Reviews processed", rating_summary["total_reviews"])
        with col3:
            st.metric("Est. time saved vs. manual review", f"{timing['pct_time_saved']}%")

        breakdown = rating_summary["sentiment_breakdown"]
        fig, ax = plt.subplots(figsize=(5, 3.2))
        labels = list(breakdown.keys())
        values = list(breakdown.values())
        colors = {"positive": "#5FAD56", "negative": "#D7263D", "neutral": "#B9AE9C"}
        bar_colors = [colors[label] for label in labels]

        fig.patch.set_facecolor("#14110F")
        ax.set_facecolor("#14110F")
        ax.bar(labels, values, color=bar_colors)
        ax.set_ylabel("% of reviews", color="#F2EBDD")
        ax.tick_params(colors="#F2EBDD")
        for spine in ax.spines.values():
            spine.set_color("#332C24")

        st.pyplot(fig)

        with st.expander("View individual predictions"):
            results_df = pd.DataFrame({
                "text": texts,
                "sentiment": [p["label"] for p in predictions],
                "confidence": [p["confidence"] for p in predictions],
            })
            st.dataframe(results_df, use_container_width=True)


def main():
    render_header()
    model = load_model()

    if model is None:
        st.error(
            "No trained model found. Run `python src/train.py` first to train and "
            "save a model to `models/sentiment_model.joblib`."
        )
        return

    tab1, tab2 = st.tabs(["Single review", "Batch analysis"])
    with tab1:
        render_single_review_panel(model)
    with tab2:
        render_batch_panel(model)


if __name__ == "__main__":
    main()
