"""API integration, parity, validation, and concurrency tests."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import unittest

from catboost import CatBoostClassifier
from fastapi.testclient import TestClient
import pandas as pd

from app.features import engineer_features
from app.main import create_app


def _build_temp_artifacts(art_dir: Path) -> dict:
    """Train a tiny CatBoost model and export artifacts for isolated API tests."""
    loan_vocab = ["Auto Loan", "Personal Loan"]
    rows = []
    for i in range(18):
        rows.append(
            {
                "Month": ["January", "February", "March"][i % 3],
                "Age": 25 + i,
                "Occupation": ["Engineer", "Teacher", "Doctor"][i % 3],
                "Annual_Income": 40000 + i * 2000,
                "Monthly_Inhand_Salary": 3200 + i * 150,
                "Num_Bank_Accounts": 2,
                "Num_Credit_Card": 3,
                "Interest_Rate": 10 + (i % 5),
                "Num_of_Loan": 1 + (i % 3),
                "Type_of_Loan": "Auto Loan, Personal Loan" if i % 2 == 0 else "Auto Loan",
                "Delay_from_due_date": i % 10,
                "Num_of_Delayed_Payment": i % 4,
                "Changed_Credit_Limit": 5.0 + i,
                "Num_Credit_Inquiries": i % 3,
                "Credit_Mix": ["Good", "Standard", "Bad"][i % 3],
                "Outstanding_Debt": 5000 + i * 300,
                "Credit_Utilization_Ratio": 25.0 + i,
                "Credit_History_Age": f"{5 + i % 10} Years and {i % 12} Months",
                "Payment_of_Min_Amount": ["No", "Yes"][i % 2],
                "Total_EMI_per_month": 200 + i * 10,
                "Amount_invested_monthly": 150 + i * 5,
                "Payment_Behaviour": [
                    "High_spent_Small_value_payments",
                    "Low_spent_Large_value_payments",
                ][i % 2],
                "Monthly_Balance": 500 + i * 20,
            }
        )

    raw_df = pd.DataFrame(rows)
    x_df = engineer_features(raw_df, loan_vocab=loan_vocab)
    y = ["Good", "Standard", "Poor"] * 6
    cat_cols = x_df.select_dtypes("object").columns.tolist()
    cat_idx = [x_df.columns.get_loc(c) for c in cat_cols]

    model = CatBoostClassifier(
        iterations=10,
        depth=3,
        loss_function="MultiClass",
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(x_df, y, cat_features=cat_idx)

    model_path = art_dir / "credit_score_catboost.cbm"
    model.save_model(str(model_path))

    classes = [str(c) for c in model.classes_]
    probas = model.predict_proba(x_df.iloc[[0]])[0]
    preds = model.predict(x_df.iloc[[0]]).reshape(-1)

    sample_record = {
        "raw_input": rows[0],
        "expected_prediction": str(preds[0]),
        "expected_probabilities": {
            cls: round(float(prob), 6) for cls, prob in zip(classes, probas)
        },
    }

    metadata = {
        "model_version": "1.0.0",
        "model_file": model_path.name,
        "classes": classes,
        "loan_vocab": loan_vocab,
        "feature_columns": x_df.columns.tolist(),
        "cat_cols": cat_cols,
        "categorical_options": {"Credit_Mix": ["Bad", "Good", "Standard"]},
        "numeric_summary": {"Age": {"min": 25.0, "median": 33.5, "max": 42.0}},
        "validation_metrics": {"tuned_catboost_macro_f1": 0.8},
        "top_features": [{"feature": "Credit_Mix", "importance": 20.0}],
    }

    (art_dir / "model_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    (art_dir / "sample_inputs.json").write_text(
        json.dumps([sample_record]), encoding="utf-8"
    )
    return sample_record


class TestCreditScoreAPI(unittest.TestCase):
    """Test API readiness, parity, validation, and concurrent predictions."""

    def test_not_ready_when_artifacts_missing(self) -> None:
        with tempfile.TemporaryDirectory() as empty_dir:
            app = create_app(Path(empty_dir))
            with TestClient(app) as client:
                self.assertEqual(client.get("/health").status_code, 200)
                self.assertEqual(client.get("/ready").status_code, 503)
                self.assertEqual(client.get("/api/v1/schema").status_code, 503)
                self.assertEqual(client.post("/api/v1/predict", json={}).status_code, 503)

    def test_predict_parity_validation_and_concurrency(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            art_dir = Path(tmp_dir)
            sample = _build_temp_artifacts(art_dir)
            app = create_app(art_dir)

            with TestClient(app) as client:
                self.assertEqual(client.get("/ready").status_code, 200)
                self.assertEqual(client.get("/api/v1/schema").status_code, 200)
                self.assertEqual(client.get("/api/v1/samples").status_code, 200)
                self.assertEqual(client.get("/").status_code, 200)

                # 1. Parity test using raw Kaggle-format sample
                res = client.post("/api/v1/predict", json=sample["raw_input"])
                self.assertEqual(res.status_code, 200, res.text)
                body = res.json()
                self.assertEqual(body["credit_score"], sample["expected_prediction"])
                for cls, exp_prob in sample["expected_probabilities"].items():
                    self.assertAlmostEqual(body["probabilities"][cls], exp_prob, places=5)

                # 2. Friendly web-form payload
                web_payload = {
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
                    "Monthly_Balance": 960,
                }
                web_res = client.post("/api/v1/predict", json=web_payload)
                self.assertEqual(web_res.status_code, 200, web_res.text)
                self.assertAlmostEqual(
                    web_res.json()["financial_summary"]["debt_to_income"], 0.2, places=4
                )

                # 3. Validation rejection (months_part > 11 -> 422)
                bad_payload = dict(web_payload, Credit_History_Months_Part=25)
                self.assertEqual(
                    client.post("/api/v1/predict", json=bad_payload).status_code, 422
                )

                # 4. Concurrent prediction requests
                def _call_predict(_idx: int) -> dict:
                    r = client.post("/api/v1/predict", json=sample["raw_input"])
                    self.assertEqual(r.status_code, 200)
                    return r.json()

                with ThreadPoolExecutor(max_workers=8) as pool:
                    results = list(pool.map(_call_predict, range(12)))

                req_ids = {item["request_id"] for item in results}
                self.assertEqual(len(req_ids), 12)
                for item in results:
                    self.assertEqual(item["credit_score"], sample["expected_prediction"])

    def test_real_artifacts_parity_if_present(self) -> None:
        real_dir = Path(__file__).resolve().parent.parent / "artifacts"
        if not (real_dir / "credit_score_catboost.cbm").exists():
            self.skipTest("Real Kaggle artifacts not yet placed in artifacts/")

        samples = json.loads((real_dir / "sample_inputs.json").read_text(encoding="utf-8"))
        app = create_app(real_dir)
        with TestClient(app) as client:
            self.assertEqual(client.get("/ready").status_code, 200)
            for idx, item in enumerate(samples):
                res = client.post("/api/v1/predict", json=item["raw_input"])
                self.assertEqual(res.status_code, 200, f"Sample {idx}: {res.text}")
                body = res.json()
                self.assertEqual(body["credit_score"], item["expected_prediction"])
                for cls, exp_prob in item["expected_probabilities"].items():
                    self.assertAlmostEqual(body["probabilities"][cls], exp_prob, places=5)


if __name__ == "__main__":
    unittest.main()

