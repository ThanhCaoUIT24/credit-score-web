"""Unit tests for the shared feature engineering pipeline."""

import unittest

import numpy as np
import pandas as pd

from app.features import (
    clean_categorical,
    clean_numeric_string,
    engineer_features,
    normalize_loan_list,
    parse_credit_history_age,
    transform_for_inference,
)


class TestFeaturePipeline(unittest.TestCase):
    """Verify cleaning, edge cases, and model column alignment."""

    def setUp(self) -> None:
        self.loan_vocab = ["Auto Loan", "Home Equity Loan", "Personal Loan"]
        self.base_payload = {
            "Month": "January",
            "Age": 32,
            "Occupation": "Engineer",
            "Annual_Income": 60000.0,
            "Monthly_Inhand_Salary": 4800.0,
            "Num_Bank_Accounts": 2,
            "Num_Credit_Card": 3,
            "Interest_Rate": 10.5,
            "Num_of_Loan": 2,
            "Type_of_Loan": "Auto Loan, and Personal Loan",
            "Delay_from_due_date": 5,
            "Num_of_Delayed_Payment": 1,
            "Changed_Credit_Limit": 12.0,
            "Num_Credit_Inquiries": 2,
            "Credit_Mix": "Good",
            "Outstanding_Debt": 12000.0,
            "Credit_Utilization_Ratio": 30.0,
            "Credit_History_Age": "10 Years and 6 Months",
            "Payment_of_Min_Amount": "No",
            "Total_EMI_per_month": 480.0,
            "Amount_invested_monthly": 240.0,
            "Payment_Behaviour": "High_spent_Small_value_payments",
            "Monthly_Balance": 960.0,
        }

    def test_clean_helpers(self) -> None:
        self.assertEqual(clean_numeric_string("__10000__"), 10000.0)
        self.assertTrue(np.isnan(clean_numeric_string("!@9#%8")))
        self.assertEqual(clean_categorical("NM"), "__MISSING__")
        self.assertEqual(parse_credit_history_age("22 Years and 3 Months"), 267.0)
        self.assertEqual(
            normalize_loan_list("Auto Loan, Not Specified, and Personal Loan"),
            ["Auto Loan", "Personal Loan"],
        )

    def test_transform_for_inference_matches_expected_columns(self) -> None:
        raw_df = engineer_features(
            pd.DataFrame([self.base_payload]),
            loan_vocab=self.loan_vocab,
        )
        metadata = {
            "loan_vocab": self.loan_vocab,
            "feature_columns": raw_df.columns.tolist(),
            "cat_cols": ["Occupation", "Credit_Mix", "Payment_of_Min_Amount", "Month", "Spent", "Value_Payments"],
        }

        model_df, summary = transform_for_inference(self.base_payload, metadata)
        self.assertEqual(model_df.columns.tolist(), metadata["feature_columns"])
        self.assertEqual(model_df["Spent"].iloc[0], "High")
        self.assertEqual(model_df["Value_Payments"].iloc[0], "Small")
        self.assertEqual(model_df["loan_Auto_Loan"].iloc[0], 1)
        self.assertEqual(model_df["loan_Home_Equity_Loan"].iloc[0], 0)
        self.assertEqual(model_df["loan_Personal_Loan"].iloc[0], 1)
        self.assertAlmostEqual(summary["debt_to_income"], 0.2, places=4)
        self.assertEqual(summary["credit_history_months"], 126)

    def test_friendly_web_inputs_and_missing_fields(self) -> None:
        raw_df = engineer_features(
            pd.DataFrame([self.base_payload]),
            loan_vocab=self.loan_vocab,
        )
        metadata = {
            "loan_vocab": self.loan_vocab,
            "feature_columns": raw_df.columns.tolist(),
            "cat_cols": ["Occupation", "Credit_Mix", "Payment_of_Min_Amount", "Month", "Spent", "Value_Payments"],
        }

        web_payload = {
            "Month": "February",
            "Age": 15,  # Outlier -> should become NaN without error
            "Occupation": None,
            "Annual_Income": 0,  # Zero denominator -> safe_divide must not crash
            "Monthly_Inhand_Salary": None,
            "Num_Bank_Accounts": 0,
            "Num_Credit_Card": 0,
            "Interest_Rate": 15.0,
            "Num_of_Loan": 0,
            "Type_of_Loan": ["Home Equity Loan"],
            "Delay_from_due_date": 0,
            "Num_of_Delayed_Payment": None,
            "Changed_Credit_Limit": 0.0,
            "Num_Credit_Inquiries": 0,
            "Credit_Mix": "Standard",
            "Outstanding_Debt": 5000.0,
            "Credit_Utilization_Ratio": 20.0,
            "Credit_History_Years": 5,
            "Credit_History_Months_Part": 4,
            "Payment_of_Min_Amount": "Yes",
            "Total_EMI_per_month": 100.0,
            "Amount_invested_monthly": 50.0,
            "Spent": None,
            "Value_Payments": None,
            "Monthly_Balance": 200.0,
        }

        model_df, summary = transform_for_inference(web_payload, metadata)
        self.assertTrue(np.isnan(model_df["Age"].iloc[0]))
        self.assertEqual(model_df["Occupation"].iloc[0], "__MISSING__")
        self.assertEqual(model_df["Spent"].iloc[0], "__MISSING__")
        self.assertEqual(model_df["Value_Payments"].iloc[0], "__MISSING__")
        self.assertEqual(model_df["loan_Home_Equity_Loan"].iloc[0], 1)
        self.assertEqual(summary["credit_history_months"], 64)
        self.assertIsNone(summary["debt_to_income"])


if __name__ == "__main__":
    unittest.main()
