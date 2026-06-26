# Movie Review Sentiment Analyzer

A sentiment analysis system that classifies movie-related tweets as **positive**, **negative**, or **neutral**, aggregates them into an overall movie rating, and ships with an interactive UI for exploring results.

Built with Python, scikit-learn (TF-IDF + Logistic Regression), and NLTK for text preprocessing.

## Features

- **Tweet classification** — TF-IDF + Logistic Regression model trained on the [Sentiment140](https://www.kaggle.com/datasets/kazanova/sentiment140) dataset, filtered down to movie-related tweets.
- **3-class sentiment** — positive / negative / neutral, where neutral is derived from low-confidence predictions on the binary-trained model.
- **Rating aggregation** — converts a batch of classified reviews into an overall 1–5 star movie rating.
- **Processing-time benchmarking** — compares automated classification speed against an estimated manual-review baseline.
- **Interactive UI** — a Streamlit app for analyzing single reviews or full batches (CSV upload or pasted text), with a sentiment breakdown chart.

## Project structure

```
movie-sentiment-analysis/
├── src/
│   ├── data_loader.py        # loads + filters Sentiment140 to movie-related tweets
│   ├── preprocessing.py      # text cleaning, stopword removal, lemmatization
│   ├── model.py              # TF-IDF + Logistic Regression classifier
│   ├── rating_aggregator.py  # aggregates predictions into an overall rating
│   └── train.py               # end-to-end training script
├── ui/
│   └── app.py                 # Streamlit interactive UI
├── tests/
│   └── test_pipeline.py       # unit tests
├── data/
│   ├── raw/                   # place the downloaded Sentiment140 CSV here
│   └── processed/             # generated filtered/cleaned datasets
├── models/                    # trained model artifacts (.joblib)
├── requirements.txt
└── README.md
```

## Setup

```bash
git clone https://github.com/<your-username>/movie-sentiment-analysis.git
cd movie-sentiment-analysis

python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

NLTK will download its `stopwords` and `wordnet` corpora automatically on first run (requires an internet connection).

## Getting the dataset

This project uses the **Sentiment140** dataset (1.6M tweets labeled positive/negative). Download it from Kaggle:

👉 https://www.kaggle.com/datasets/kazanova/sentiment140

Place the file at:

```
data/raw/training.1600000.processed.noemoticon.csv
```

The pipeline filters this general tweet dataset down to ones containing movie-related keywords (`movie`, `film`, `cinema`, `actor`, `trailer`, etc.) so the resulting model is trained specifically on movie-review-style language.

## Training the model

```bash
python src/train.py --sample-size 1000
```

This will:
1. Load and filter the raw dataset to movie-related tweets
2. Clean and normalize the text
3. Train a TF-IDF + Logistic Regression classifier
4. Print accuracy and a classification report
5. Save the trained model to `models/sentiment_model.joblib`

Optional flags:
- `--data <path>` — custom path to the raw CSV
- `--sample-size <n>` — number of tweets to sample (default: 1000)

## Running the interactive UI

```bash
streamlit run ui/app.py
```

The UI supports:
- **Single review analysis** — paste any text and get an instant sentiment label + confidence score
- **Batch analysis** — upload a CSV (with a `text` column) or paste multiple reviews to get an aggregated rating, sentiment breakdown chart, and estimated time savings vs. manual review

> Note: train a model first (`python src/train.py`) — the UI loads `models/sentiment_model.joblib` on startup.

## Running tests

```bash
pip install pytest
pytest tests/
```

## How the neutral class works

Sentiment140 only provides binary positive/negative labels. To support 3-class output, the model is trained on the binary labels, but at inference time, predictions where the model's confidence falls below a threshold (default `0.60`) are reclassified as **neutral** rather than forced into positive/negative. This threshold is configurable in `SentimentClassifier`.

## License

MIT
