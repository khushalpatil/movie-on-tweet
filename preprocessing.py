"""
preprocessing.py
Text cleaning and normalization utilities for tweet sentiment analysis.
"""

import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

_NLTK_RESOURCES = ["stopwords", "wordnet", "omw-1.4"]


def ensure_nltk_resources():
    """Download required NLTK resources if not already present."""
    for resource in _NLTK_RESOURCES:
        try:
            nltk.data.find(f"corpora/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)


ensure_nltk_resources()

STOPWORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
MENTION_PATTERN = re.compile(r"@\w+")
HASHTAG_SYMBOL_PATTERN = re.compile(r"#")
NON_ALPHA_PATTERN = re.compile(r"[^a-zA-Z\s]")
MULTISPACE_PATTERN = re.compile(r"\s+")


def clean_tweet(text: str) -> str:
    """
    Clean a single tweet: lowercase, strip URLs/mentions/hashtags/punctuation,
    remove stopwords, and lemmatize remaining tokens.

    Args:
        text: raw tweet text.

    Returns:
        Cleaned, normalized text string.
    """
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = URL_PATTERN.sub("", text)
    text = MENTION_PATTERN.sub("", text)
    text = HASHTAG_SYMBOL_PATTERN.sub("", text)  # keep word, drop '#'
    text = NON_ALPHA_PATTERN.sub(" ", text)
    text = MULTISPACE_PATTERN.sub(" ", text).strip()

    tokens = text.split()
    tokens = [
        LEMMATIZER.lemmatize(tok)
        for tok in tokens
        if tok not in STOPWORDS and len(tok) > 2
    ]
    return " ".join(tokens)


def clean_dataframe(df, text_column: str = "text", output_column: str = "clean_text"):
    """
    Apply clean_tweet() across an entire DataFrame column.

    Args:
        df: pandas DataFrame containing tweet text.
        text_column: name of the column with raw text.
        output_column: name of the column to store cleaned text.

    Returns:
        DataFrame with the new cleaned text column added.
    """
    df[output_column] = df[text_column].apply(clean_tweet)
    df = df[df[output_column].str.len() > 0].reset_index(drop=True)
    return df
