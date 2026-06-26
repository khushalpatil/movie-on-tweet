"""
data_loader.py
Loads the Sentiment140 dataset and filters tweets relevant to movie reviews.

Sentiment140 format: 1.6M tweets labeled 0 (negative) or 4 (positive).
Columns: target, id, date, flag, user, text
Dataset info: http://help.sentiment140.com/for-students
"""

import os
import re
import pandas as pd
from pathlib import Path

# Keywords used to filter generic tweets down to movie-review-related ones.
MOVIE_KEYWORDS = [
    "movie", "movies", "film", "films", "cinema", "watched", "theater",
    "theatre", "actor", "actress", "director", "screenplay", "trailer",
    "blockbuster", "sequel", "oscar", "boxoffice", "imdb"
]

RAW_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
PROCESSED_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"

SENTIMENT140_COLUMNS = ["target", "id", "date", "flag", "user", "text"]


def load_raw_dataset(csv_path: str) -> pd.DataFrame:
    """
    Load the raw Sentiment140 CSV.

    Download the dataset manually from:
    https://www.kaggle.com/datasets/kazanova/sentiment140
    and place 'training.1600000.processed.noemoticon.csv' inside data/raw/

    Args:
        csv_path: path to the raw Sentiment140 CSV file.

    Returns:
        DataFrame with columns: target, id, date, flag, user, text
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}.\n"
            "Download it from https://www.kaggle.com/datasets/kazanova/sentiment140 "
            "and place it in data/raw/"
        )

    df = pd.read_csv(
        csv_path,
        encoding="latin-1",
        names=SENTIMENT140_COLUMNS,
        header=None,
    )
    return df


def filter_movie_related(df: pd.DataFrame, keywords=None) -> pd.DataFrame:
    """
    Filter tweets to keep only ones likely related to movie reviews,
    based on keyword presence in the tweet text.

    Args:
        df: raw tweet DataFrame with a 'text' column.
        keywords: optional custom list of keywords; defaults to MOVIE_KEYWORDS.

    Returns:
        Filtered DataFrame containing only movie-related tweets.
    """
    keywords = keywords or MOVIE_KEYWORDS
    pattern = "|".join(rf"\b{kw}\b" for kw in keywords)

    mask = df["text"].str.contains(pattern, case=False, regex=True, na=False)
    filtered = df.loc[mask].copy()
    return filtered.reset_index(drop=True)


def map_sentiment_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Map Sentiment140's numeric target (0/4) to readable labels and
    introduce a 'neutral' class for tweets with mixed/ambiguous signals.

    Sentiment140 only has positive(4)/negative(0) natively. To support a
    3-class (positive/negative/neutral) system as described in the project,
    we treat the original label as positive/negative ground truth, and let
    the trained model itself predict neutral at inference time based on
    confidence thresholds (see model.py).
    """
    label_map = {0: "negative", 4: "positive"}
    df["sentiment"] = df["target"].map(label_map)
    return df


def build_dataset(raw_csv_path: str, sample_size: int = None, save: bool = True) -> pd.DataFrame:
    """
    Full pipeline: load raw data, filter to movie-related tweets, map labels.

    Args:
        raw_csv_path: path to raw Sentiment140 CSV.
        sample_size: optional cap on number of rows returned (for quick runs).
        save: whether to save the processed dataset to data/processed/.

    Returns:
        Cleaned, labeled DataFrame ready for preprocessing.
    """
    df = load_raw_dataset(raw_csv_path)
    df = filter_movie_related(df)
    df = map_sentiment_labels(df)

    if sample_size:
        df = df.sample(n=min(sample_size, len(df)), random_state=42).reset_index(drop=True)

    if save:
        PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        out_path = PROCESSED_DATA_DIR / "movie_tweets.csv"
        df.to_csv(out_path, index=False)
        print(f"Saved {len(df)} movie-related tweets to {out_path}")

    return df


if __name__ == "__main__":
    raw_path = RAW_DATA_DIR / "training.1600000.processed.noemoticon.csv"
    dataset = build_dataset(str(raw_path), sample_size=1000)
    print(dataset["sentiment"].value_counts())
