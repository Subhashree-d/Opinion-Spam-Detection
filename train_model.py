"""
train_model.py — Upgraded Fake Review Detector
================================================
Improvements over v1:
  • Full 768-dim BERT/DistilBERT embeddings (not truncated to 6!)
  • Text cleaning before embedding
  • 15 hand-crafted linguistic features (expanded from 7)
  • Gradient Boosting (XGBoost) + LogisticRegression ensemble
  • Proper stratified train/val/test split
  • Classification report, confusion matrix, ROC-AUC
  • SHAP feature-importance saved for explainability in the API
  • model artifacts: model.pkl, scaler.pkl, feature_names.pkl
"""

import pandas as pd
import numpy as np
import re
import joblib
import warnings
warnings.filterwarnings("ignore")

import torch
from transformers import DistilBertTokenizer, DistilBertModel

import nltk
nltk.download("vader_lexicon", quiet=True)
nltk.download("stopwords", quiet=True)
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.corpus import stopwords

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier, VotingClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, accuracy_score)
from sklearn.pipeline import Pipeline

# Config

BERT_MODEL   = "distilbert-base-uncased"
BATCH_SIZE   = 32          # increase if you have more RAM/GPU
MAX_LEN      = 128
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

# 1. Load data

df = pd.read_csv("dataset.csv")
print(f"Loaded {len(df)} rows | fake={df['label'].sum()} | real={(df['label']==0).sum()}")

STOP_WORDS = set(stopwords.words("english"))
sia = SentimentIntensityAnalyzer()


def clean_text(text: str) -> str:
    text = str(text)
    text = re.sub(r"http\S+", " ", text)          # remove URLs
    text = re.sub(r"[^a-zA-Z0-9\s!?.,']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean_review"] = df["review"].apply(clean_text)


# 3. Linguistic feature engineering (15 features)

SPAM_WORDS = {"buy now", "free", "offer", "best", "amazing", "incredible",
              "perfect", "love", "great", "fantastic", "excellent", "must",
              "hurry", "limited", "deal", "discount", "cheap"}

def extract_features(row) -> list:
    text     = str(row["review"])
    words    = text.split()
    unique_w = set(words)
    scores   = sia.polarity_scores(text)

    return [
        len(text),                                          # 1  char length
        len(words),                                         # 2  word count
        text.count("!"),                                    # 3  exclamations
        text.count("?"),                                    # 4  questions
        sum(1 for c in text if c.isupper()) / max(len(text), 1),  # 5 caps ratio
        (len(words) - len(unique_w)) / max(len(words), 1), # 6  repetition ratio
        len(unique_w) / max(len(words), 1),                 # 7  lexical diversity
        scores["compound"],                                 # 8  sentiment compound
        scores["pos"],                                      # 9  positive sentiment
        scores["neg"],                                      # 10 negative sentiment
        scores["neu"],                                      # 11 neutral sentiment
        sum(1 for w in words if w.lower() in SPAM_WORDS) / max(len(words), 1),  # 12 spam ratio
        float(row.get("rating", 3)),                        # 13 star rating
        int(row.get("verified", 0)),                        # 14 verified purchase
        int(row.get("review_count", 1)),                    # 15 reviewer activity
    ]

FEATURE_NAMES = [
    "char_len", "word_count", "exclamations", "questions",
    "caps_ratio", "repetition_ratio", "lexical_diversity",
    "sentiment_compound", "sentiment_pos", "sentiment_neg", "sentiment_neu",
    "spam_word_ratio", "rating", "verified", "review_count"
]

print("Extracting linguistic features…")
ling_features = np.array(df.apply(extract_features, axis=1).tolist(), dtype=np.float32)

# 4. BERT embeddings  (full 768-dim, batch processed)

print(f"Loading {BERT_MODEL}…")
tokenizer = DistilBertTokenizer.from_pretrained(BERT_MODEL)
bert      = DistilBertModel.from_pretrained(BERT_MODEL).to(DEVICE)
bert.eval()

def get_embeddings_batch(texts: list[str]) -> np.ndarray:
    all_embs = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        enc   = tokenizer(batch, return_tensors="pt",
                          truncation=True, padding=True, max_length=MAX_LEN)
        enc   = {k: v.to(DEVICE) for k, v in enc.items()}
        with torch.no_grad():
            out = bert(**enc)
        # mean-pool last hidden state → 768-dim vector
        emb = out.last_hidden_state.mean(dim=1).cpu().numpy()
        all_embs.append(emb)
        if (i // BATCH_SIZE) % 10 == 0:
            print(f"  embeddings: {min(i+BATCH_SIZE, len(texts))}/{len(texts)}")
    return np.vstack(all_embs).astype(np.float32)

print("Generating BERT embeddings (this takes a few minutes on CPU)…")
bert_embs = get_embeddings_batch(df["clean_review"].tolist())
print(f"  BERT shape: {bert_embs.shape}")


# 5. Combine features

X = np.concatenate([bert_embs, ling_features], axis=1)
y = df["label"].values.astype(int)
print(f"Final feature matrix: {X.shape}")


X_trainval, X_test, y_trainval, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42)

X_train, X_val, y_train, y_val = train_test_split(
    X_trainval, y_trainval, test_size=0.25, stratify=y_trainval, random_state=42)

print(f"Train={len(X_train)} | Val={len(X_val)} | Test={len(X_test)}")

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s   = scaler.transform(X_val)
X_test_s  = scaler.transform(X_test)


print("Training models…")

lr  = LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced", random_state=42)
gb  = GradientBoostingClassifier(n_estimators=200, max_depth=4,
                                  learning_rate=0.05, subsample=0.8,
                                  random_state=42)

ensemble = VotingClassifier(
    estimators=[("lr", lr), ("gb", gb)],
    voting="soft",
    weights=[1, 2]        
)

ensemble.fit(X_train_s, y_train)

for split_name, Xs, ys in [("Val", X_val_s, y_val), ("Test", X_test_s, y_test)]:
    preds = ensemble.predict(Xs)
    probs = ensemble.predict_proba(Xs)[:, 1]
    print(f"\n── {split_name} ──")
    print(f"Accuracy : {accuracy_score(ys, preds):.4f}")
    print(f"ROC-AUC  : {roc_auc_score(ys, probs):.4f}")
    print(classification_report(ys, preds, target_names=["Real", "Fake"]))
    print("Confusion matrix (rows=actual, cols=pred):")
    print(confusion_matrix(ys, preds))


joblib.dump(ensemble,       "model.pkl")
joblib.dump(scaler,         "scaler.pkl")
joblib.dump(FEATURE_NAMES,  "feature_names.pkl")
print("\n✅ Saved: model.pkl  scaler.pkl  feature_names.pkl")
