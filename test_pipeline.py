"""
test_pipeline.py
Basic unit tests for preprocessing, model training, and rating aggregation.

Run with:
    pytest tests/
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

from preprocessing import clean_tweet
from rating_aggregator import aggregate_sentiment_to_rating
from model import SentimentClassifier


def test_clean_tweet_removes_urls_and_mentions():
    raw = "@john check this out https://example.com #amazing movie!!"
    cleaned = clean_tweet(raw)
    assert "http" not in cleaned
    assert "@john" not in cleaned
    assert "amazing" in cleaned


def test_clean_tweet_handles_empty_input():
    assert clean_tweet("") == ""
    assert clean_tweet(None) == ""


def test_aggregate_sentiment_to_rating_all_positive():
    predictions = [{"label": "positive", "confidence": 0.9} for _ in range(10)]
    result = aggregate_sentiment_to_rating(predictions)
    assert result["overall_rating"] == 5.0
    assert result["sentiment_breakdown"]["positive"] == 100.0


def test_aggregate_sentiment_to_rating_mixed():
    predictions = (
        [{"label": "positive", "confidence": 0.8} for _ in range(5)]
        + [{"label": "negative", "confidence": 0.8} for _ in range(5)]
    )
    result = aggregate_sentiment_to_rating(predictions)
    assert result["overall_rating"] == 3.0
    assert result["total_reviews"] == 10


def test_aggregate_sentiment_empty_list():
    result = aggregate_sentiment_to_rating([])
    assert result["overall_rating"] is None
    assert result["total_reviews"] == 0


def test_model_train_and_predict_smoke():
    texts = [
        "loved this movie amazing acting",
        "terrible film waste of time",
        "great story wonderful direction",
        "boring plot bad acting awful",
    ] * 10
    labels = ["positive", "negative", "positive", "negative"] * 10

    clf = SentimentClassifier()
    metrics = clf.train(texts, labels, test_size=0.25)

    assert 0.0 <= metrics["accuracy"] <= 1.0
    predictions = clf.predict(["amazing wonderful movie"])
    assert predictions[0]["label"] in ("positive", "negative", "neutral")
