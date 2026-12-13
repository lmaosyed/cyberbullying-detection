# Architecture

Explore a transparent text-classification and moderation workflow with a browser dashboard.

## Data flow

Text or CSV → normalization → TF-IDF → classifier → explanation and review.

## Code map

`src/train.py` trains models; `src/predict.py` produces explanations; `backend/app.py` exposes the API; `frontend/` contains the console.

## Boundaries

A fresh clone uses 16 synthetic examples only: this proves the workflow, not classification quality. To evaluate a real dataset, place a licensed CSV at dataset/toxic_comments.csv and retrain. There is no multi-user authentication; run locally. Never load untrusted pickle/joblib models. Labels support human review and can be wrong.
