from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from transformers import DistilBertTokenizer, DistilBertModel
import numpy as np
import joblib
import pandas as pd
import re
import requests
from bs4 import BeautifulSoup
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
import torch
import os


# Setup

nltk.download("vader_lexicon", quiet=True)
nltk.download("stopwords", quiet=True)

app = Flask(__name__)
CORS(app)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# Load Models

BERT_MODEL = "distilbert-base-uncased"
tokenizer  = DistilBertTokenizer.from_pretrained(BERT_MODEL)
bert       = DistilBertModel.from_pretrained(BERT_MODEL).to(DEVICE)
bert.eval()

clf           = joblib.load("model.pkl")
scaler        = joblib.load("scaler.pkl")
feature_names = joblib.load("feature_names.pkl")

sia = SentimentIntensityAnalyzer()

SPAM_WORDS = {
    "buy now", "free", "offer", "best", "amazing", "incredible",
    "perfect", "love", "great", "fantastic", "excellent", "must",
    "hurry", "limited", "deal", "discount", "cheap"
}


def clean_text(text):
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\s!?.,']", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def get_embedding(text):
    enc = tokenizer(text, return_tensors="pt", truncation=True,
                    padding=True, max_length=128)
    enc = {k: v.to(DEVICE) for k, v in enc.items()}
    with torch.no_grad():
        out = bert(**enc)
    return out.last_hidden_state.mean(dim=1).cpu().numpy()[0]


def extract_features(text, verified, rating, review_count):
    words = text.split()
    unique_w = set(words)
    scores = sia.polarity_scores(text)

    return np.array([
        len(text),
        len(words),
        text.count("!"),
        text.count("?"),
        sum(1 for c in text if c.isupper()) / max(len(text), 1),
        (len(words) - len(unique_w)) / max(len(words), 1),
        len(unique_w) / max(len(words), 1),
        scores["compound"],
        scores["pos"],
        scores["neg"],
        scores["neu"],
        sum(1 for w in words if w.lower() in SPAM_WORDS) / max(len(words), 1),
        float(rating),
        int(verified),
        int(review_count),
    ], dtype=np.float32)


def explain_prediction(text, ling, pred, prob):
    reasons = []
    fn = feature_names

    if ling[fn.index("caps_ratio")] > 0.30:
        reasons.append("Too many CAPITAL letters")
    if ling[fn.index("exclamations")] > 3:
        reasons.append("Too many exclamation marks")
    if ling[fn.index("spam_word_ratio")] > 0.05:
        reasons.append("Contains promotional words")
    if ling[fn.index("sentiment_compound")] > 0.85:
        reasons.append("Overly positive sentiment")

    if not reasons:
        reasons.append("Detected using ML model")

    return reasons



@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.json or {}

    review = data.get("review", "").strip()
    verified = bool(data.get("verified", False))
    review_count = int(data.get("review_count", 1))
    rating = float(data.get("rating", 3.0))

    if len(review) < 5:
        return jsonify({"result": "Invalid Review", "confidence": 0})

    text = review.lower()

    #RULE-BASED DETECTION
    if (
        text.count("!") > 5 or
        sum(1 for c in review if c.isupper()) > 20 or
        any(word in text for word in ["buy now", "limited offer", "deal", "must buy"])
    ):
        return jsonify({
            "result": "Fake Review ❌",
            "confidence": 0.95,
            "label": 1,
            "reasons": ["Spam-like writing detected"],
            "review_used": review
        })

    if review_count <= 2 and not verified:
        return jsonify({
            "result": "Fake Review ❌",
            "confidence": 0.9,
            "label": 1,
            "reasons": ["Low activity account"],
            "review_used": review
        })

    # ML Prediction
    cleaned = clean_text(review)
    emb = get_embedding(cleaned)
    ling = extract_features(cleaned, verified, rating, review_count)

    X_raw = np.concatenate([emb, ling * 10]).reshape(1, -1)
    X_scaled = scaler.transform(X_raw)

    pred = clf.predict(X_scaled)[0]
    prob = clf.predict_proba(X_scaled)[0][1]

    result = "Fake Review ❌" if pred == 1 else "Genuine Review ✅"

    return jsonify({
        "result": result,
        "confidence": round(float(prob), 4),
        "label": int(pred),
        "reasons": explain_prediction(review, ling, pred, prob),
        "review_used": review
    })



if __name__ == "__main__":
    app.run(debug=True)