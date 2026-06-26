"""
model.py
Trains and serves the sentiment classification model.

Pipeline: TF-IDF vectorization + Logistic Regression.
Supports 3-class output (positive / negative / neutral) by applying a
confidence threshold on the binary-trained model's predicted probabilities.
"""

from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

# If the model's confidence for its top class is below this, classify as neutral.
NEUTRAL_CONFIDENCE_THRESHOLD = 0.60


class SentimentClassifier:
    """TF-IDF + Logistic Regression sentiment classifier with neutral-zone support."""

    def __init__(self, max_features: int = 5000, neutral_threshold: float = NEUTRAL_CONFIDENCE_THRESHOLD):
        self.vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2))
        self.model = LogisticRegression(max_iter=1000, class_weight="balanced")
        self.neutral_threshold = neutral_threshold
        self.is_fitted = False

    def train(self, texts, labels, test_size: float = 0.2, random_state: int = 42):
        """
        Train the classifier on cleaned text and binary labels (positive/negative).

        Args:
            texts: iterable of cleaned tweet strings.
            labels: iterable of 'positive'/'negative' string labels.
            test_size: fraction of data held out for evaluation.
            random_state: seed for reproducibility.

        Returns:
            dict with accuracy, classification_report, and confusion_matrix.
        """
        X = self.vectorizer.fit_transform(texts)
        X_train, X_test, y_train, y_test = train_test_split(
            X, labels, test_size=test_size, random_state=random_state, stratify=labels
        )

        self.model.fit(X_train, y_train)
        self.is_fitted = True

        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)

        return {
            "accuracy": accuracy,
            "classification_report": classification_report(y_test, y_pred),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
            "test_size": len(y_test),
        }

    def predict(self, texts):
        """
        Predict sentiment for one or more cleaned text strings, applying the
        neutral-zone threshold to low-confidence predictions.

        Args:
            texts: a string or list of cleaned text strings.

        Returns:
            list of dicts: [{"label": "positive", "confidence": 0.87}, ...]
        """
        if not self.is_fitted:
            raise RuntimeError("Model has not been trained or loaded yet.")

        if isinstance(texts, str):
            texts = [texts]

        X = self.vectorizer.transform(texts)
        probs = self.model.predict_proba(X)
        classes = self.model.classes_

        results = []
        for prob_row in probs:
            top_idx = int(np.argmax(prob_row))
            top_label = str(classes[top_idx])
            top_confidence = float(prob_row[top_idx])

            if top_confidence < self.neutral_threshold:
                label = "neutral"
            else:
                label = top_label

            results.append({"label": label, "confidence": round(top_confidence, 4)})

        return results

    def save(self, filename: str = "sentiment_model.joblib"):
        """Persist the fitted vectorizer + model to disk."""
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        path = MODELS_DIR / filename
        joblib.dump({"vectorizer": self.vectorizer, "model": self.model,
                     "neutral_threshold": self.neutral_threshold}, path)
        print(f"Model saved to {path}")
        return path

    @classmethod
    def load(cls, filename: str = "sentiment_model.joblib"):
        """Load a previously trained model from disk."""
        path = MODELS_DIR / filename
        if not path.exists():
            raise FileNotFoundError(f"No saved model found at {path}. Train one first.")

        data = joblib.load(path)
        clf = cls(neutral_threshold=data["neutral_threshold"])
        clf.vectorizer = data["vectorizer"]
        clf.model = data["model"]
        clf.is_fitted = True
        return clf
