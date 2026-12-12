# Credit Score Classification — End-to-End ML Web App

An end-to-end production machine learning web application that classifies personal credit scores into **`Good`**, **`Standard`**, or **`Poor`** using **CatBoost**, **FastAPI**, **Tailwind CSS + Vanilla JS**, and **Docker**.

The project converts a Kaggle training notebook into a zero-skew inference service with a shared feature-engineering pipeline, automated Kaggle parity tests, concurrency safety, and single-container deployment.

---

## Key Highlights

- **Leakage-Aware Training (`train_model.py`)**:
  - Uses `StratifiedGroupKFold(n_splits=5)` grouped by `Customer_ID` so the same customer never leaks across train and validation splits.
  - Handles dirty real-world strings (`__10000__`, `!@9#%8`, `NM`, `_______`) and preserves all 50,000 test rows without dropping missing `Credit_History_Age` or outlier `Age` values.
  - Engineers **47 features** (6 categorical + 41 numerical), including multi-hot loan types (`loan_vocab`), credit history duration in months, payment behaviour splits (`Spent`, `Value_Payments`), financial ratios (`debt_to_income`, `emi_to_salary`, `balance_to_salary`, etc.), and `log1p` transforms.
  - Tunes `CatBoostClassifier` (`MultiClass`, `TotalF1`, `auto_class_weights="Balanced"`) with **Optuna** (`30` trials) and exports native binary `.cbm` artifacts + metadata.
- **Zero Train–Serving Skew (`app/features.py`)**:
  - Uses the exact same cleaning and feature-engineering transformations at inference time.
  - Safeguards single-row API payloads against missing fields, `object` dtypes, and zero denominators.
  - Accepts both user-friendly web form fields (separate years/months, loan checkbox list, `Spent` / `Value_Payments` dropdowns) and raw Kaggle-style strings.
- **Production FastAPI Backend (`app/main.py`, `app/model_service.py`, `app/schemas.py`)**:
  - Loads `credit_score_catboost.cbm` and `model_metadata.json` once on startup via FastAPI `lifespan`.
  - Exposes `/health` (liveness) and `/ready` (readiness returning `503` if artifacts are missing).
  - Runs synchronous inference routes on FastAPI's threadpool without blocking the event loop, with unique `X-Request-ID` headers and structured latency logging.
- **Responsive Web UI (`frontend/index.html`, `frontend/app.js`)**:
  - Single-page interface served directly by FastAPI (`/` and `/static`) with no Node.js build step required.
  - Dynamically loads dropdown options, loan types, validation metrics, top features, and sample profiles from `/api/v1/schema` and `/api/v1/samples`.
- **Dockerized & Cloud-Ready (`Dockerfile`, `docker-compose.yml`)**:
  - `python:3.12-slim` image running as non-root `appuser`, built-in `HEALTHCHECK`, configurable `UVICORN_WORKERS`, `CATBOOST_THREADS`, and `$PORT` support.

---

## Architecture

```text
Browser (HTML + Tailwind CSS + Vanilla JS)
   │
   ├── GET  /                  ──► Serves frontend/index.html
   ├── GET  /static/app.js     ──► Serves frontend/app.js
   ├── GET  /ready             ──► Model readiness check (200 / 503)
   ├── GET  /api/v1/schema     ──► Dynamic UI options, metrics & top features
   ├── GET  /api/v1/samples    ──► Sample test profiles from Kaggle
   └── POST /api/v1/predict    ──► FastAPI + Pydantic validation
                                      │
                                      ▼
                            app/features.py (47 features)
                                      │
                                      ▼
                            CatBoostClassifier (.cbm)
                                      │
                                      ▼
                            Prediction + Probabilities + Financial Ratios
```

---

## Project Structure

```text
Deploy_model/
├── app/
│   ├── __init__.py
│   ├── features.py          # Shared cleaning & feature engineering pipeline
│   ├── main.py              # FastAPI app, middleware, endpoints & static serving
│   ├── model_service.py     # CatBoost model lifecycle & thread-safe inference
│   └── schemas.py           # Pydantic v2 request/response contracts
├── artifacts/
│   ├── credit_score_catboost.cbm   # Trained CatBoost native binary model
│   ├── model_metadata.json         # Feature order, loan_vocab, stats & metrics
│   └── sample_inputs.json          # Golden Kaggle samples for parity testing
├── frontend/
│   ├── index.html           # Responsive UI (Tailwind CSS CDN)
│   └── app.js               # Dynamic schema loading & prediction rendering
├── tests/
│   ├── test_features.py     # Unit tests for cleaning & single-row edge cases
│   └── test_api.py          # API readiness, 422 validation, concurrency & parity tests
├── train_model.py           # Kaggle training, Optuna tuning & artifact export script
├── requirements.txt         # Pinned production dependencies
├── Dockerfile               # Production container (non-root user + healthcheck)
├── docker-compose.yml       # Local/VPS compose setup with read-only artifacts volume
├── .dockerignore
├── .env.example
└── .gitignore
```

---

## Model & Validation Summary

From `artifacts/model_metadata.json`:

| Metric / Property | Value |
| --- | --- |
| Model | `CatBoostClassifier` (`MultiClass`, `TotalF1`, `Balanced`) |
| Total Engineered Features | `47` (`6` categorical, `41` numerical) |
| Validation Split | `StratifiedGroupKFold` (grouped by `Customer_ID`) |
| Baseline CatBoost Macro F1 | `0.6701` |
| Tuned CatBoost Macro F1 (Optuna, 30 trials) | `0.6656` |
| Top Features | `Credit_Mix`, `Interest_Rate`, `Outstanding_Debt`, `Delay_from_due_date`, `Month_Num` |

---

## Quick Start (Local Python)

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Run automated tests** (includes 5-sample Kaggle parity & 12-request concurrency checks):
   ```bash
   python3 -m unittest discover -s tests -v
   ```
3. **Start the web server**:
   ```bash
   uvicorn app.main:app --reload
   ```
4. Open **http://127.0.0.1:8000** for the Web UI, or **http://127.0.0.1:8000/docs** for interactive Swagger API docs.

---

## Run with Docker

### Build & Run directly
```bash
docker build -t credit-score-web:1.0.0 .
docker run -d --name credit-score-web --restart unless-stopped \
  -p 8000:8000 \
  -e UVICORN_WORKERS=2 \
  -e CATBOOST_THREADS=1 \
  credit-score-web:1.0.0
```

### Or using Docker Compose
```bash
cp .env.example .env
docker compose up -d --build
```

---

## Deploying to Render (Free Tier)

1. Connect this GitHub repository to **Render** as a **Web Service**.
2. Set **Language / Runtime** to **Docker** and **Instance Type** to **Free** (`512 MB RAM`).
3. Add Environment Variables to fit comfortably within `512 MB RAM`:
   - `UVICORN_WORKERS=1`
   - `CATBOOST_THREADS=1`
4. Set **Health Check Path** to `/health`.

---

## API Usage Example

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "Month": "January",
    "Age": 32,
    "Occupation": "Engineer",
    "Annual_Income": 60000,
    "Monthly_Inhand_Salary": 4800,
    "Num_Bank_Accounts": 2,
    "Num_Credit_Card": 3,
    "Interest_Rate": 10.5,
    "Num_of_Loan": 2,
    "Type_of_Loan": ["Auto Loan", "Personal Loan"],
    "Delay_from_due_date": 5,
    "Num_of_Delayed_Payment": 1,
    "Changed_Credit_Limit": 12.0,
    "Num_Credit_Inquiries": 2,
    "Credit_Mix": "Good",
    "Outstanding_Debt": 12000,
    "Credit_Utilization_Ratio": 30.0,
    "Credit_History_Years": 10,
    "Credit_History_Months_Part": 6,
    "Payment_of_Min_Amount": "No",
    "Total_EMI_per_month": 480,
    "Amount_invested_monthly": 240,
    "Spent": "High",
    "Value_Payments": "Small",
    "Monthly_Balance": 960
  }'
```

Sample response:
```json
{
  "request_id": "5e15ddbc",
  "credit_score": "Good",
  "confidence": 0.604939,
  "probabilities": {
    "Good": 0.604939,
    "Poor": 0.096209,
    "Standard": 0.298852
  },
  "financial_summary": {
    "debt_to_income": 0.2,
    "emi_to_salary": 0.1,
    "investment_to_salary": 0.05,
    "balance_to_salary": 0.2,
    "loan_type_count": 2,
    "credit_history_months": 126.0
  },
  "model_version": "1.0.0",
  "latency_ms": 32.34
}
```
