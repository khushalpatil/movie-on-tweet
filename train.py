"""
train.py
End-to-end training script: load data -> preprocess -> train model -> evaluate -> save.

Usage:
    python src/train.py --data data/raw/training.1600000.processed.noemoticon.csv --sample-size 1000
"""

import argparse

from data_loader import build_dataset, RAW_DATA_DIR
from preprocessing import clean_dataframe
from model import SentimentClassifier


def main():
    parser = argparse.ArgumentParser(description="Train movie tweet sentiment classifier")
    parser.add_argument(
        "--data",
        type=str,
        default=str(RAW_DATA_DIR / "training.1600000.processed.noemoticon.csv"),
        help="Path to raw Sentiment140 CSV",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=1000,
        help="Number of movie-related tweets to sample for training",
    )
    args = parser.parse_args()

    print(f"Loading and filtering dataset from {args.data} ...")
    df = build_dataset(args.data, sample_size=args.sample_size)

    print("Cleaning text ...")
    df = clean_dataframe(df)

    print(f"Training on {len(df)} tweets ...")
    clf = SentimentClassifier()
    metrics = clf.train(df["clean_text"], df["sentiment"])

    print(f"\nAccuracy: {metrics['accuracy']:.2%}")
    print("\nClassification Report:")
    print(metrics["classification_report"])

    clf.save()
    print("\nDone. Model saved to models/sentiment_model.joblib")


if __name__ == "__main__":
    main()
