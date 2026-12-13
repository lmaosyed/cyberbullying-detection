# Cyberbullying Detection Console

Explore a transparent text-classification and moderation workflow with a browser dashboard.

**Stack:** Python 3.12, Flask, pandas, scikit-learn, TF-IDF, Logistic Regression.

![Manual comment analysis using the synthetic demo model](docs/images/preview.png)

## What you can explore

- Single-text and batch classification with configurable thresholds.
- Token contributions, confusion matrices, and comparison with Naive Bayes.
- Moderation history, analytics, and CSV-upload analysis.

## Quick start

Run from the repository root. Python commands assume Python 3.12; JavaScript projects use Node.js 24. On Windows, activate virtual environments with `.venv\Scripts\activate`.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m src.train
python -m backend.app
```

http://127.0.0.1:5000

## How it works

Text or CSV → normalization → TF-IDF → classifier → explanation and review.

`src/train.py` trains models; `src/predict.py` produces explanations; `backend/app.py` exposes the API; `frontend/` contains the console.

## Validate changes

```sh
pip install pytest
python -m pytest -q
```

See [verification notes](docs/VERIFICATION.md) for the checks performed and their boundaries.

## Scope and limitations

A fresh clone uses 16 synthetic examples only: this proves the workflow, not classification quality. To evaluate a real dataset, place a licensed CSV at dataset/toxic_comments.csv and retrain. There is no multi-user authentication; run locally. Never load untrusted pickle/joblib models. Labels support human review and can be wrong.

Local credentials, personal records, uploads, recordings, and generated model/data files are excluded. See [security notes](SECURITY.md) and [contributing](CONTRIBUTING.md).
