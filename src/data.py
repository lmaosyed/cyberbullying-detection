from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "dataset" / "toxic_comments.csv"
USERNAME_COLUMNS = ["username", "user", "user_name", "author", "screen_name", "handle"]


SAMPLE_ROWS = [
    {"comment_text": "You are such an idiot and nobody wants you here.", "toxic": 1, "insult": 1, "threat": 0},
    {"comment_text": "Thanks for explaining your point so clearly.", "toxic": 0, "insult": 0, "threat": 0},
    {"comment_text": "Shut up, loser. Your opinion is trash.", "toxic": 1, "insult": 1, "threat": 0},
    {"comment_text": "I disagree, but I appreciate the discussion.", "toxic": 0, "insult": 0, "threat": 0},
    {"comment_text": "I will find you and make you regret this.", "toxic": 1, "insult": 0, "threat": 1},
    {"comment_text": "This is a helpful update for the whole team.", "toxic": 0, "insult": 0, "threat": 0},
    {"comment_text": "Your work is stupid and completely worthless.", "toxic": 1, "insult": 1, "threat": 0},
    {"comment_text": "Could you share a source for that claim?", "toxic": 0, "insult": 0, "threat": 0},
    {"comment_text": "Go away, nobody likes you.", "toxic": 1, "insult": 1, "threat": 0},
    {"comment_text": "Great job catching that issue early.", "toxic": 0, "insult": 0, "threat": 0},
    {"comment_text": "You are pathetic and should delete your account.", "toxic": 1, "insult": 1, "threat": 0},
    {"comment_text": "Let's keep the thread focused on the bug report.", "toxic": 0, "insult": 0, "threat": 0},
    {"comment_text": "I hate your dumb posts.", "toxic": 1, "insult": 1, "threat": 0},
    {"comment_text": "This patch makes the app much easier to use.", "toxic": 0, "insult": 0, "threat": 0},
    {"comment_text": "You're a moron if you believe that.", "toxic": 1, "insult": 1, "threat": 0},
    {"comment_text": "Please be careful with personal information.", "toxic": 0, "insult": 0, "threat": 0},
]


def normalize_comment_frame(df: pd.DataFrame) -> pd.DataFrame:
    text_column = "comment_text" if "comment_text" in df.columns else "text"
    if text_column not in df.columns:
        raise ValueError("Dataset must include a 'comment_text' or 'text' column.")

    df = df.rename(columns={text_column: "comment_text"}).copy()
    label_columns = [
        col
        for col in ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
        if col in df.columns
    ]
    if label_columns:
        df["label"] = df[label_columns].max(axis=1).astype(int)
    elif "label" in df.columns:
        df["label"] = df["label"].astype(int)
    else:
        df["label"] = 0
    username_column = next((col for col in USERNAME_COLUMNS if col in df.columns), None)
    if username_column:
        df["username"] = df[username_column].fillna("").astype(str)
    else:
        df["username"] = ""
    return df[["comment_text", "label", "username"]].dropna(subset=["comment_text"])


def load_comments() -> pd.DataFrame:
    if DATASET_PATH.exists():
        df = pd.read_csv(DATASET_PATH)
    else:
        df = pd.DataFrame(SAMPLE_ROWS)
    return normalize_comment_frame(df)
