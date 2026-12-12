"""Shared feature engineering pipeline matching train_model.py."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

MONTH_MAP: dict[str, int] = {
    "January": 1,
    "February": 2,
    "March": 3,
    "April": 4,
    "May": 5,
    "June": 6,
    "July": 7,
    "August": 8,
    "September": 9,
    "October": 10,
    "November": 11,
    "December": 12,
}

NUMERIC_LIKE_COLS: list[str] = [
    "Age",
    "Annual_Income",
    "Monthly_Inhand_Salary",
    "Num_Bank_Accounts",
    "Num_Credit_Card",
    "Interest_Rate",
    "Num_of_Loan",
    "Delay_from_due_date",
    "Num_of_Delayed_Payment",
    "Changed_Credit_Limit",
    "Num_Credit_Inquiries",
    "Outstanding_Debt",
    "Credit_Utilization_Ratio",
    "Total_EMI_per_month",
    "Amount_invested_monthly",
    "Monthly_Balance",
]

RAW_CAT_COLS: list[str] = [
    "Occupation",
    "Credit_Mix",
    "Payment_of_Min_Amount",
    "Month",
]

SKEWED_COLS: list[str] = [
    "Annual_Income",
    "Monthly_Inhand_Salary",
    "Outstanding_Debt",
    "Total_EMI_per_month",
    "Amount_invested_monthly",
    "Monthly_Balance",
]

_INVALID_STRINGS = {
    "",
    "_",
    "__",
    "___",
    "_______",
    "nan",
    "None",
    "NA",
    "NM",
    "!@9#%8",
}


def clean_numeric_string(x: Any) -> float:
    """Clean dirty numeric strings such as '__10000__', '!@9#%8', or 'NM'."""
    if pd.isna(x):
        return np.nan
    s = str(x).strip()
    if s in _INVALID_STRINGS:
        return np.nan
    s = s.replace("_", "").replace(",", "").replace(" ", "")
    s = re.sub(r"[^0-9.\-]", "", s)
    if s in {"", "-", ".", "-."}:
        return np.nan
    val = pd.to_numeric(s, errors="coerce")
    return float(val) if pd.notna(val) else np.nan


def clean_categorical(x: Any) -> str:
    """Normalize missing or garbage categorical values to '__MISSING__'."""
    if pd.isna(x):
        return "__MISSING__"
    s = str(x).strip()
    if s in _INVALID_STRINGS:
        return "__MISSING__"
    return s


def parse_credit_history_age(x: Any) -> float:
    """Parse '22 Years and 3 Months' into total months."""
    if pd.isna(x):
        return np.nan
    s = str(x)
    year_match = re.search(r"(\d+)\s*Years?", s)
    month_match = re.search(r"(\d+)\s*Months?", s)
    years = int(year_match.group(1)) if year_match else 0
    months = int(month_match.group(1)) if month_match else 0
    total = years * 12 + months
    return float(total) if total > 0 else np.nan


def process_payment_behaviour(df: pd.DataFrame) -> pd.DataFrame:
    """Split 'High_spent_Small_value_payments' into Spent and Value_Payments."""
    df = df.copy()
    pb = df["Payment_Behaviour"].replace("!@9#%8", np.nan)
    split = pb.where(pb.notna(), "").astype(str).str.split("_", expand=True)
    df["Spent"] = split[0] if 0 in split.columns else np.nan
    df["Value_Payments"] = split[2] if 2 in split.columns else np.nan
    df.loc[pb.isna(), ["Spent", "Value_Payments"]] = np.nan
    df.drop(columns=["Payment_Behaviour"], inplace=True)
    return df


def normalize_loan_list(x: Any) -> list[str]:
    """Normalize a Type_of_Loan string into a list of individual loan names."""
    if pd.isna(x):
        return []
    s = str(x).strip()
    if s in {"", "_", "__", "_______", "nan", "None", "Not Specified"}:
        return []
    s = s.replace(" and ", ", ")
    loans: list[str] = []
    for part in s.split(","):
        cleaned = re.sub(r"\s+", " ", part.strip())
        if cleaned and cleaned != "Not Specified":
            loans.append(cleaned)
    return loans


def add_loan_features(df: pd.DataFrame, loan_vocab: list[str]) -> pd.DataFrame:
    """Add loan_type_count and multi-hot binary columns for each loan type."""
    df = df.copy()
    loan_lists = df["Type_of_Loan"].apply(normalize_loan_list)
    df["loan_type_count"] = loan_lists.apply(len)
    for loan in loan_vocab:
        col = "loan_" + re.sub(r"[^A-Za-z0-9]+", "_", loan).strip("_")
        df[col] = loan_lists.apply(lambda xs, target=loan: int(target in xs))
    df.drop(columns=["Type_of_Loan"], inplace=True)
    return df


def safe_divide(a: pd.Series, b: pd.Series) -> pd.Series:
    """Elementwise division guarding against zero denominators and object dtypes."""
    a_num = pd.to_numeric(a, errors="coerce")
    b_num = pd.to_numeric(b, errors="coerce")
    return a_num / (b_num.replace(0, np.nan) + 1e-6)


def add_financial_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute domain-specific financial ratios and log1p-transformed columns."""
    df = df.copy()
    df["debt_to_income"] = safe_divide(df["Outstanding_Debt"], df["Annual_Income"])
    df["emi_to_salary"] = safe_divide(df["Total_EMI_per_month"], df["Monthly_Inhand_Salary"])
    df["investment_to_salary"] = safe_divide(df["Amount_invested_monthly"], df["Monthly_Inhand_Salary"])
    df["balance_to_salary"] = safe_divide(df["Monthly_Balance"], df["Monthly_Inhand_Salary"])
    df["cards_per_bank_account"] = safe_divide(df["Num_Credit_Card"], df["Num_Bank_Accounts"])
    df["delayed_payments_per_loan"] = safe_divide(df["Num_of_Delayed_Payment"], df["Num_of_Loan"])
    credit_accounts = (
        pd.to_numeric(df["Num_Bank_Accounts"], errors="coerce")
        + pd.to_numeric(df["Num_Credit_Card"], errors="coerce")
    )
    df["inquiries_per_credit_account"] = safe_divide(df["Num_Credit_Inquiries"], credit_accounts)
    df["debt_per_credit_account"] = safe_divide(df["Outstanding_Debt"], credit_accounts)
    for col in SKEWED_COLS:
        if col in df.columns:
            col_num = pd.to_numeric(df[col], errors="coerce")
            df[f"log1p_{col}"] = np.log1p(col_num.clip(lower=0))
    return df


def engineer_features(df: pd.DataFrame, loan_vocab: list[str] | None = None) -> pd.DataFrame:
    """Run the full cleaning and feature engineering pipeline on raw inputs."""
    df = df.copy()

    for col in NUMERIC_LIKE_COLS:
        if col in df.columns:
            df[col] = df[col].apply(clean_numeric_string)

    if "Age" in df.columns:
        df.loc[(df["Age"] < 18) | (df["Age"] > 100), "Age"] = np.nan

    for col in RAW_CAT_COLS:
        if col in df.columns:
            df[col] = df[col].apply(clean_categorical)

    if "Month" in df.columns:
        df["Month_Num"] = df["Month"].map(MONTH_MAP)

    if "Payment_Behaviour" in df.columns:
        df = process_payment_behaviour(df)
        df["Spent"] = df["Spent"].apply(clean_categorical)
        df["Value_Payments"] = df["Value_Payments"].apply(clean_categorical)

    if "Credit_History_Age" in df.columns:
        df["Credit_History_Months"] = df["Credit_History_Age"].apply(parse_credit_history_age)
        df.drop(columns=["Credit_History_Age"], inplace=True)

    if "Type_of_Loan" in df.columns:
        df = add_loan_features(df, loan_vocab if loan_vocab else [])

    df = add_financial_features(df)
    return df


def build_raw_dataframe(payload: dict[str, Any]) -> pd.DataFrame:
    """Normalize a web/API payload dict into a single-row raw DataFrame."""
    row = dict(payload)

    # Support list of loan types from frontend checkboxes
    if isinstance(row.get("Type_of_Loan"), list):
        loans = [str(item).strip() for item in row["Type_of_Loan"] if str(item).strip()]
        row["Type_of_Loan"] = ", ".join(loans) if loans else None

    # Support separate Years + Months inputs from frontend form
    if "Credit_History_Age" not in row:
        years = row.pop("Credit_History_Years", None)
        months = row.pop("Credit_History_Months_Part", None)
        if years is not None or months is not None:
            y_val = int(years or 0)
            m_val = int(months or 0)
            row["Credit_History_Age"] = f"{y_val} Years and {m_val} Months"
        else:
            row["Credit_History_Age"] = None
    else:
        row.pop("Credit_History_Years", None)
        row.pop("Credit_History_Months_Part", None)

    # Support separate Spent + Value_Payments dropdowns from frontend form
    if "Payment_Behaviour" not in row:
        spent = row.pop("Spent", None)
        value_payments = row.pop("Value_Payments", None)
        if spent and value_payments:
            row["Payment_Behaviour"] = f"{spent}_spent_{value_payments}_value_payments"
        else:
            row["Payment_Behaviour"] = None
    else:
        row.pop("Spent", None)
        row.pop("Value_Payments", None)

    return pd.DataFrame([row])


def transform_for_inference(
    payload: dict[str, Any],
    metadata: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, float | int | None]]:
    """Transform a raw payload into exact model-ready features and summary ratios."""
    raw_df = build_raw_dataframe(payload)
    engineered = engineer_features(raw_df, loan_vocab=metadata["loan_vocab"])

    feature_columns: list[str] = metadata["feature_columns"]
    missing_cols = [col for col in feature_columns if col not in engineered.columns]
    if missing_cols:
        raise ValueError(f"Missing engineered feature columns: {missing_cols}")

    model_df = engineered[feature_columns].copy()
    for cat_col in metadata["cat_cols"]:
        model_df[cat_col] = model_df[cat_col].astype(str)

    def _clean_metric(val: Any) -> float | int | None:
        if pd.isna(val):
            return None
        if isinstance(val, (int, np.integer)):
            return int(val)
        return round(float(val), 4)

    summary = {
        "debt_to_income": _clean_metric(model_df["debt_to_income"].iloc[0]),
        "emi_to_salary": _clean_metric(model_df["emi_to_salary"].iloc[0]),
        "investment_to_salary": _clean_metric(model_df["investment_to_salary"].iloc[0]),
        "balance_to_salary": _clean_metric(model_df["balance_to_salary"].iloc[0]),
        "loan_type_count": _clean_metric(model_df["loan_type_count"].iloc[0]),
        "credit_history_months": _clean_metric(model_df["Credit_History_Months"].iloc[0]),
    }
    return model_df, summary

