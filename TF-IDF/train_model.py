# train_model.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

from preprocess import clean_text  # Make sure preprocess.py is in the same directory or accessible via PYTHONPATH

# Load the dataset
df = pd.read_csv('data/deceptive-opinion.csv')

# Clean the reviews
df['clean_review'] = df['review'].apply(clean_text)

# Map labels: deceptive = 1 (Fake), truthful = 0 (Genuine)
df['label'] = df['label'].map({'deceptive': 1, 'truthful': 0})

# Features and target
X = df['clean_review']
y = df['label']

# TF-IDF Vectorization
vectorizer = TfidfVectorizer(max_features=5000)
X_vec = vectorizer.fit_transform(X)

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X_vec, y, test_size=0.2, random_state=42)

# Model Training
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predictions
preds = model.predict(X_test)

# Evaluation
accuracy = accuracy_score(y_test, preds)
print(f"\n✅ Model trained successfully.")
print(f"🎯 Accuracy: {accuracy * 100:.2f}%")
print("\n📝 Classification Report:\n")
print(classification_report(y_test, preds, target_names=["Genuine", "Fake"]))

# Save model and vectorizer
joblib.dump(model, 'models/model.pkl')

joblib.dump(vectorizer, 'models/vectorizer.pkl')
