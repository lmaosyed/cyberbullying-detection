from __future__ import annotations

import json
import random
import sys
from collections import Counter
from io import BytesIO
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import DATASET_PATH, load_comments, normalize_comment_frame
from src.evaluate import load_metrics
from src.predict import predict_dataframe, predict_text, summarize_predictions
from src.train import train_models


FRONTEND_DIR = ROOT / "frontend"
HISTORY_PATH = ROOT / "storage" / "history.json"
MODERATION_PATH = ROOT / "storage" / "moderation_actions.json"
USERNAMES = ["Aarav", "Maya", "Riya", "Kabir", "Nina", "Dev", "Sara", "Ishaan"]


def create_app() -> Flask:
    app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="")
    app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
    CORS(app, origins=["http://localhost:5000", "http://127.0.0.1:5000"])
    HISTORY_PATH.parent.mkdir(exist_ok=True)

    @app.errorhandler(ValueError)
    def invalid_input(error):
        return jsonify({"error": str(error)}), 400

    @app.get("/")
    def index():
        return send_from_directory(FRONTEND_DIR, "index.html")

    @app.get("/dashboard")
    def dashboard():
        return send_from_directory(FRONTEND_DIR, "dashboard.html")

    @app.get("/get_comments")
    def get_comments():
        requested = int(request.args.get("count", 30))
        count = min(max(requested, 20), 50)
        df = load_comments()
        sample = df.sample(n=min(count, len(df)), replace=len(df) < count, random_state=random.randint(1, 99999))
        now = datetime.now(timezone.utc)
        comments = []
        for idx, row in enumerate(sample.itertuples()):
            comments.append(
                {
                    "id": f"c-{idx}-{random.randint(1000, 9999)}",
                    "username": random.choice(USERNAMES),
                    "timestamp": (now - timedelta(minutes=random.randint(1, 240))).isoformat(),
                    "text": row.comment_text,
                }
            )
        return jsonify({"comments": comments})

    @app.post("/predict")
    def predict():
        payload = request.get_json(force=True)
        if not isinstance(payload, dict) or not isinstance(payload.get("text"), str) or not payload["text"].strip():
            return jsonify({"error": "Provide a non-empty text string."}), 400
        result = predict_text(payload.get("text", ""), payload.get("threshold", 0.5))
        append_history(result)
        return jsonify(result)

    @app.post("/analyze_batch")
    def analyze_batch():
        payload = request.get_json(force=True)
        threshold = payload.get("threshold", 0.5)
        comments = payload.get("comments", [])
        predictions = []
        for comment in comments:
            text = comment.get("text", comment) if isinstance(comment, dict) else comment
            result = predict_text(text, threshold)
            if isinstance(comment, dict):
                result["id"] = comment.get("id")
                result["username"] = comment.get("username")
                result["timestamp"] = comment.get("timestamp")
            predictions.append(result)
        append_history(*predictions)
        return jsonify({"predictions": predictions, "summary": summarize_predictions(predictions)})

    @app.get("/metrics")
    def metrics():
        return jsonify(load_metrics())

    @app.route("/history", methods=["GET", "POST"])
    def history():
        if request.method == "POST":
            payload = request.get_json(force=True)
            append_history(payload)
            return jsonify({"ok": True})
        return jsonify({"history": read_history()})

    @app.route("/moderation_actions", methods=["GET", "POST", "DELETE"])
    def moderation_actions():
        if request.method == "POST":
            payload = request.get_json(force=True)
            append_moderation_action(payload)
            return jsonify({"ok": True})
        if request.method == "DELETE":
            payload = request.get_json(force=True)
            deleted = delete_moderation_action(payload.get("action_id", ""))
            return jsonify({"ok": deleted})
        return jsonify({"actions": read_moderation_actions()})

    @app.get("/analytics")
    def analytics():
        return jsonify(build_analytics())

    @app.post("/scan_full_dataset")
    def scan_full_dataset():
        payload = request.get_json(force=True)
        threshold = float(payload.get("threshold", 0.5))
        if not DATASET_PATH.exists():
            return jsonify({"error": "No dataset found."}), 400
        report = build_scan_report(pd.read_csv(DATASET_PATH), threshold, "Current dataset")
        return jsonify(report)

    @app.post("/analyze_uploaded_dataset")
    def analyze_uploaded_dataset():
        uploaded = request.files.get("file")
        threshold = float(request.form.get("threshold", 0.5))
        if not uploaded:
            return jsonify({"error": "No file uploaded."}), 400
        report = build_scan_report(pd.read_csv(BytesIO(uploaded.read())), threshold, uploaded.filename or "Uploaded dataset")
        return jsonify(report)

    @app.post("/train")
    def train():
        return jsonify(train_models())

    return app


def read_history() -> list[dict]:
    if not HISTORY_PATH.exists():
        return []
    try:
        return json.loads(HISTORY_PATH.read_text())
    except json.JSONDecodeError:
        return []


def read_moderation_actions() -> list[dict]:
    if not MODERATION_PATH.exists():
        return []
    try:
        return json.loads(MODERATION_PATH.read_text())
    except json.JSONDecodeError:
        return []


def append_history(*items: dict):
    history = read_history()
    for item in items:
        history.append(
            {
                "text": item.get("text", ""),
                "prediction": item.get("label", item.get("prediction", "")),
                "confidence": item.get("confidence", 0),
                "severity": item.get("severity", "safe"),
                "username": item.get("username", "tester"),
                "flagged_words": item.get("flagged_words", []),
                "top_terms": item.get("top_terms", []),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )
    HISTORY_PATH.write_text(json.dumps(history[-500:], indent=2))


def append_moderation_action(item: dict):
    actions = read_moderation_actions()
    timestamp = datetime.now(timezone.utc).isoformat()
    actions.append(
        {
            "action_id": f"a-{int(datetime.now(timezone.utc).timestamp() * 1000)}-{random.randint(1000, 9999)}",
            "comment_id": item.get("id", ""),
            "username": item.get("username", "unknown"),
            "text": item.get("text", ""),
            "action": item.get("action", "flagged"),
            "prediction": item.get("label", item.get("prediction", "")),
            "confidence": item.get("confidence", 0),
            "severity": item.get("severity", ""),
            "flagged_words": item.get("flagged_words", []),
            "timestamp": timestamp,
        }
    )
    MODERATION_PATH.write_text(json.dumps(actions[-500:], indent=2))


def delete_moderation_action(action_id: str) -> bool:
    actions = read_moderation_actions()
    kept = [item for item in actions if item.get("action_id") != action_id]
    if len(kept) == len(actions):
        return False
    MODERATION_PATH.write_text(json.dumps(kept, indent=2))
    return True


def build_analytics() -> dict:
    history = read_history()
    actions = read_moderation_actions()
    total = len(history)
    toxic = sum(1 for item in history if item.get("prediction") == "toxic")
    confidence_values = [float(item.get("confidence") or 0) for item in history]
    severity_counts = Counter(item.get("severity", "safe") for item in history)
    action_counts = Counter(item.get("action", "unknown") for item in actions)
    word_counts = Counter(
        word
        for item in history
        for word in item.get("flagged_words", [])
        if word
    )
    if not word_counts:
        word_counts = Counter(
            term.get("term")
            for item in history
            for term in item.get("top_terms", [])
            if isinstance(term, dict) and term.get("term")
        )
    confidence_bands = {
        "0-40%": sum(1 for value in confidence_values if value < 0.4),
        "40-60%": sum(1 for value in confidence_values if 0.4 <= value < 0.6),
        "60-80%": sum(1 for value in confidence_values if 0.6 <= value < 0.8),
        "80-100%": sum(1 for value in confidence_values if value >= 0.8),
    }
    threshold_impact = {
        "0.30": sum(1 for value in confidence_values if value >= 0.30),
        "0.50": sum(1 for value in confidence_values if value >= 0.50),
        "0.70": sum(1 for value in confidence_values if value >= 0.70),
        "0.90": sum(1 for value in confidence_values if value >= 0.90),
    }
    return {
        "total_analyzed": total,
        "toxic": toxic,
        "safe": total - toxic,
        "toxic_ratio": round(toxic / total, 4) if total else 0,
        "average_confidence": round(sum(confidence_values) / total, 4) if total else 0,
        "severity_distribution": dict(severity_counts),
        "confidence_bands": confidence_bands,
        "threshold_impact": threshold_impact,
        "top_toxic_words": word_counts.most_common(8),
        "action_counts": dict(action_counts),
    }


def evaluation_for(df: pd.DataFrame, predictions: list[dict], has_ground_truth: bool) -> dict | None:
    if not has_ground_truth:
        return None
    truth = df["label"].astype(int).tolist()
    predicted = [1 if item["label"] == "toxic" else 0 for item in predictions]
    cm = confusion_matrix(truth, predicted, labels=[0, 1])
    return {
        "accuracy": round(float(accuracy_score(truth, predicted)), 4),
        "precision": round(float(precision_score(truth, predicted, zero_division=0)), 4),
        "recall": round(float(recall_score(truth, predicted, zero_division=0)), 4),
        "f1": round(float(f1_score(truth, predicted, zero_division=0)), 4),
        "confusion_matrix": cm.tolist(),
    }


def build_scan_report(raw_df: pd.DataFrame, threshold: float, dataset_name: str) -> dict:
    has_ground_truth = any(
        column in raw_df.columns for column in ["label", "toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
    )
    normalized = normalize_comment_frame(raw_df)
    predictions = predict_dataframe(normalized, threshold, detailed=False)
    summary = summarize_predictions(predictions)
    toxic_predictions = [item for item in predictions if item["label"] == "toxic"]
    usernames = {item["username"] for item in toxic_predictions if item.get("username")}
    top_risky = []
    for item in sorted(predictions, key=lambda item: item["confidence"], reverse=True)[:10]:
        enriched = predict_text(item["text"], threshold)
        enriched["username"] = item.get("username", "")
        top_risky.append(enriched)
    return {
        "dataset_name": dataset_name,
        "threshold": threshold,
        "summary": {
            **summary,
            "dataset_rows": int(len(normalized)),
            "users_to_flag": len(usernames),
        },
        "evaluation": evaluation_for(normalized, predictions, has_ground_truth),
        "high_risk_examples": top_risky,
        "dashboard_metrics": load_metrics(),
    }


app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
