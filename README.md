# Sentiment Analysis on Social Media using AI/ML

This project aims to automatically identify and classify emotions expressed in online posts from platforms like Twitter/X, Reddit, Instagram, YouTube, and news discussions. The system categorizes text into Positive, Negative, Neutral, or Sarcasm sentiments.

## Features

- **Data Collection**: Live data from social media using APIs (Tweepy, NewsAPI, PRAW).
- **Preprocessing & NLP**: Text cleaning, normalization, tokenization, lemmatization, feature extraction (TF-IDF, Word2Vec, BERT).
- **Model Development**: Traditional ML (Logistic Regression, SVM, Random Forest, XGBoost) and Deep Learning (DNN, LSTM, BERT).
- **Evaluation**: Metrics like Accuracy, Precision, Recall, F1-Score, AUC-ROC.
- **Explainable AI**: SHAP and LIME for model interpretability.
- **Deployment**: Real-time interface with Flask/Streamlit, dashboards for trends, word clouds, etc.

## Installation

1. Clone the repository.
2. Install dependencies: `pip install -r requirements.txt`
3. Download NLTK data: `python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt'); nltk.download('wordnet')"`
4. For SpaCy: `python -m spacy download en_core_web_sm`

## Usage

- Run data collection scripts in `src/data_collection/`
- Preprocess data with `src/preprocessing/`
- Train models in `src/models/`
- Evaluate in `src/evaluation/`
- Deploy with `src/deployment/app.py`

## Project Structure

- `src/data_collection/`: Scripts for collecting data from APIs.
- `src/preprocessing/`: Text cleaning and feature extraction.
- `src/models/`: Model training scripts.
- `src/evaluation/`: Evaluation and XAI.
- `src/deployment/`: Web app for real-time predictions.
- `tests/`: Unit tests.
- `notebooks/`: Jupyter notebooks for exploration.