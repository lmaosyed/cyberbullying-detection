from __future__ import annotations

from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from src.data import load_comments
from src.preprocess import clean_text


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "model"
MODEL_PATH = MODEL_DIR / "model.pkl"
VECTORIZER_PATH = MODEL_DIR / "vectorizer.pkl"
METRICS_PATH = MODEL_DIR / "metrics.json"


def train_models() -> dict:
    MODEL_DIR.mkdir(exist_ok=True)
    df = load_comments()
    cleaned = df["comment_text"].map(clean_text)
    labels = df["label"].astype(int)

    stratify = labels if labels.nunique() > 1 and labels.value_counts().min() >= 2 else None
    x_train, x_test, y_train, y_test = train_test_split(
        cleaned,
        labels,
        test_size=0.25,
        random_state=42,
        stratify=stratify,
    )

    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    x_train_vec = vectorizer.fit_transform(x_train)
    x_test_vec = vectorizer.transform(x_test)

    logistic = LogisticRegression(max_iter=1000, class_weight="balanced")
    logistic.fit(x_train_vec, y_train)

    naive_bayes = MultinomialNB()
    naive_bayes.fit(x_train_vec, y_train)

    y_pred = logistic.predict(x_test_vec)
    nb_pred = naive_bayes.predict(x_test_vec)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    nb_cm = confusion_matrix(y_test, nb_pred, labels=[0, 1])
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "confusion_matrix": cm.tolist(),
        "false_positives": int(cm[0][1]),
        "false_negatives": int(cm[1][0]),
        "training_rows": int(len(df)),
        "primary_model": "LogisticRegression",
        "comparison_model": "MultinomialNB",
        "model_comparison": {
            "Logistic Regression": {
                "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
                "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
                "false_positives": int(cm[0][1]),
                "false_negatives": int(cm[1][0]),
            },
            "Naive Bayes": {
                "accuracy": round(float(accuracy_score(y_test, nb_pred)), 4),
                "precision": round(float(precision_score(y_test, nb_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, nb_pred, zero_division=0)), 4),
                "f1": round(float(f1_score(y_test, nb_pred, zero_division=0)), 4),
                "false_positives": int(nb_cm[0][1]),
                "false_negatives": int(nb_cm[1][0]),
            },
        },
    }

    joblib.dump(logistic, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    joblib.dump(metrics, METRICS_PATH)
    return metrics


if __name__ == "__main__":
    print(train_models())
