"""
rating_aggregator.py
Aggregates per-tweet sentiment predictions into an overall movie rating,
and tracks processing-time savings vs. a manual-review baseline.
"""

import time
from collections import Counter


def aggregate_sentiment_to_rating(predictions: list) -> dict:
    """
    Convert a list of per-tweet sentiment predictions into an overall
    movie rating on a 1-5 scale, plus a breakdown of sentiment distribution.

    Args:
        predictions: list of dicts like [{"label": "positive", "confidence": 0.9}, ...]

    Returns:
        dict with overall_rating (1-5), sentiment_breakdown (%), and total_reviews.
    """
    if not predictions:
        return {"overall_rating": None, "sentiment_breakdown": {}, "total_reviews": 0}

    labels = [p["label"] for p in predictions]
    counts = Counter(labels)
    total = len(labels)

    positive_pct = counts.get("positive", 0) / total
    negative_pct = counts.get("negative", 0) / total
    neutral_pct = counts.get("neutral", 0) / total

    # Map net sentiment to a 1-5 star scale.
    # net_score ranges from -1 (all negative) to +1 (all positive).
    net_score = positive_pct - negative_pct
    overall_rating = round(3 + (net_score * 2), 1)  # centers neutral at 3 stars
    overall_rating = max(1.0, min(5.0, overall_rating))

    return {
        "overall_rating": overall_rating,
        "sentiment_breakdown": {
            "positive": round(positive_pct * 100, 1),
            "negative": round(negative_pct * 100, 1),
            "neutral": round(neutral_pct * 100, 1),
        },
        "total_reviews": total,
    }


def benchmark_processing_time(classify_fn, texts: list, manual_seconds_per_review: float = 15.0) -> dict:
    """
    Measure automated processing time vs. an estimated manual-review baseline,
    to quantify time savings (mirrors the 20%/35% reduction metrics).

    Args:
        classify_fn: a callable that takes a list of texts and returns predictions.
        texts: list of cleaned review texts to process.
        manual_seconds_per_review: assumed average time a human takes per review.

    Returns:
        dict with automated_seconds, manual_baseline_seconds, and pct_time_saved.
    """
    start = time.time()
    classify_fn(texts)
    automated_seconds = time.time() - start

    manual_baseline_seconds = manual_seconds_per_review * len(texts)
    pct_time_saved = round(
        (1 - (automated_seconds / manual_baseline_seconds)) * 100, 2
    ) if manual_baseline_seconds > 0 else 0.0

    return {
        "automated_seconds": round(automated_seconds, 4),
        "manual_baseline_seconds": round(manual_baseline_seconds, 2),
        "pct_time_saved": pct_time_saved,
        "reviews_processed": len(texts),
    }
