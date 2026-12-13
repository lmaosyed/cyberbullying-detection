from __future__ import annotations

from pathlib import Path

import joblib

from src.train import METRICS_PATH, train_models


def load_metrics() -> dict:
    if not Path(METRICS_PATH).exists():
        return train_models()
    return joblib.load(METRICS_PATH)


if __name__ == "__main__":
    print(load_metrics())
