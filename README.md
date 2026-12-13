# Credit Score Classification Web App

Production web application for predicting personal credit scores (`Good`, `Standard`, `Poor`) using **CatBoost**, **FastAPI**, **Tailwind CSS + Vanilla JS**, and **Docker**.

- **Live Web App:** https://credit-score-web.onrender.com/ *(Free tier may take ~50s to wake up after 15m idle)*
- **API Docs (Swagger):** https://credit-score-web.onrender.com/docs

---

## Stack & Model Summary

| Component | Details |
| --- | --- |
| Model | `CatBoostClassifier` (`MultiClass`, `TotalF1`, `auto_class_weights="Balanced"`) |
| Validation | `StratifiedGroupKFold(n_splits=5)` grouped by `Customer_ID` |
| Features | `47` engineered features (`6` categorical, `41` numerical) |
| Validation Macro F1 | `0.6701` (Baseline CatBoost) / `0.6656` (Optuna-tuned, 30 trials) |
| Backend | FastAPI `0.166.0`, Pydantic `2.13.4`, Uvicorn `0.56.0`, CatBoost `1.2.10` |
| Frontend | HTML5, Tailwind CSS (CDN), Vanilla ES6 JS (served at `/`) |
| Deployment | Docker (`python:3.12-slim`, non-root `appuser`, `/health` check) |

---

## Project Structure

```text
.
├── app/
│   ├── features.py          # Shared cleaning & feature engineering (zero train-serving skew)
│   ├── schemas.py           # Pydantic request/response validation
│   ├── model_service.py     # Model loading & thread-safe inference
│   └── main.py              # FastAPI routes, logging & static frontend serving
├── artifacts/
│   ├── credit_score_catboost.cbm
│   ├── model_metadata.json
│   └── sample_inputs.json
├── frontend/
│   ├── index.html
│   └── app.js
├── tests/
│   ├── test_features.py
│   └── test_api.py
├── train_model.py           # Kaggle training, Optuna tuning & artifact export
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── .env.example
```

---

## API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Web UI (`frontend/index.html`) |
| `GET` | `/health` | Liveness check (`200`) |
| `GET` | `/ready` | Readiness check (`200` when model loaded, `503` otherwise) |
| `GET` | `/api/v1/schema` | Dropdown options, `loan_vocab`, metrics & top features |
| `GET` | `/api/v1/samples` | Raw sample profiles from `sample_inputs.json` |
| `POST` | `/api/v1/predict` | Returns `credit_score`, `probabilities`, `confidence`, `financial_summary` |

---

## Run Locally

```bash
pip install -r requirements.txt
python3 -m unittest discover -s tests -v
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000` (Web UI) or `http://127.0.0.1:8000/docs` (Swagger UI).

---

## Run with Docker

```bash
docker build -t credit-score-web:1.0.0 .
docker run -d --name credit-score-web --restart unless-stopped \
  -p 8000:8000 \
  -e UVICORN_WORKERS=2 \
  -e CATBOOST_THREADS=1 \
  credit-score-web:1.0.0
```

Or with Docker Compose:
```bash
cp .env.example .env
docker compose up -d --build
```

**Render Free Tier settings:** Language `Docker`, Health Check Path `/health`, env vars `UVICORN_WORKERS=1`, `CATBOOST_THREADS=1`.
