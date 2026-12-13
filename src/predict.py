from __future__ import annotations

from collections import Counter
from pathlib import Path

import joblib
import pandas as pd

from src.preprocess import clean_text, preprocessing_steps
from src.train import MODEL_PATH, VECTORIZER_PATH, train_models


TOXIC_TERMS = {
    "idiot", "stupid", "loser", "trash", "dumb", "moron", "pathetic",
    "worthless", "hate", "shut", "regret", "threat", "kill", "ugly",
}


def ensure_model():
    if not Path(MODEL_PATH).exists() or not Path(VECTORIZER_PATH).exists():
        train_models()
    return joblib.load(MODEL_PATH), joblib.load(VECTORIZER_PATH)


def severity_for(probability: float) -> str:
    if probability >= 0.8:
        return "high"
    if probability >= 0.6:
        return "medium"
    if probability >= 0.4:
        return "low"
    return "safe"


def top_contributing_terms(text: str, limit: int = 5) -> list[dict]:
    model, vectorizer = ensure_model()
    transformed = vectorizer.transform([clean_text(text)])
    feature_names = vectorizer.get_feature_names_out()
    coefs = getattr(model, "coef_", [[0]])[0]
    contributions = transformed.multiply(coefs).tocoo()
    scored = sorted(
        (
            {"term": feature_names[col], "score": round(float(value), 4)}
            for _, col, value in zip(contributions.row, contributions.col, contributions.data)
            if value > 0
        ),
        key=lambda item: item["score"],
        reverse=True,
    )
    return scored[:limit]


def flagged_words(text: str) -> list[str]:
    tokens = clean_text(text).split()
    flagged = [token for token in tokens if token in TOXIC_TERMS]
    if flagged:
        return sorted(set(flagged))
    return [item["term"] for item in top_contributing_terms(text, 3)]


def fast_flagged_words_from_processed(processed_text: str) -> list[str]:
    return sorted({token for token in processed_text.split() if token in TOXIC_TERMS})


def predict_text(text: str, threshold: float = 0.5) -> dict:
    model, vectorizer = ensure_model()
    threshold = min(max(float(threshold), 0.3), 0.9)
    processed = clean_text(text)
    vector = vectorizer.transform([processed])
    probability = float(model.predict_proba(vector)[0][1])
    label = "toxic" if probability >= threshold else "safe"
    return {
        "text": text,
        "processed": processed,
        "label": label,
        "confidence": round(probability, 4),
        "severity": severity_for(probability) if label == "toxic" else "safe",
        "flagged_words": flagged_words(text) if label == "toxic" else [],
        "top_terms": top_contributing_terms(text),
        "preprocessing": preprocessing_steps(text),
    }


def predict_dataframe(df: pd.DataFrame, threshold: float = 0.5, detailed: bool = False) -> list[dict]:
    model, vectorizer = ensure_model()
    threshold = min(max(float(threshold), 0.3), 0.9)
    processed_texts = df["comment_text"].fillna("").astype(str).map(clean_text)
    matrix = vectorizer.transform(processed_texts)
    probabilities = model.predict_proba(matrix)[:, 1]
    predictions = []
    for row, processed, probability in zip(df.itertuples(index=False), processed_texts, probabilities):
        label = "toxic" if probability >= threshold else "safe"
        text = getattr(row, "comment_text", "")
        flagged = fast_flagged_words_from_processed(processed) if label == "toxic" else []
        predictions.append(
            {
                "text": text,
                "username": getattr(row, "username", "") or "",
                "label": label,
                "confidence": round(float(probability), 4),
                "severity": severity_for(float(probability)) if label == "toxic" else "safe",
                "flagged_words": flagged if not detailed else (flagged_words(text) if label == "toxic" else []),
                "processed": processed,
            }
        )
    return predictions


def summarize_predictions(predictions: list[dict]) -> dict:
    total = len(predictions)
    toxic = sum(1 for item in predictions if item["label"] == "toxic")
    severities = Counter(item["severity"] for item in predictions)
    words = Counter(word for item in predictions for word in item.get("flagged_words", []))
    return {
        "total": total,
        "toxic": toxic,
        "safe": total - toxic,
        "toxic_ratio": round(toxic / total, 4) if total else 0,
        "severity_distribution": dict(severities),
        "frequent_toxic_words": words.most_common(8),
    }
