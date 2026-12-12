"""Pydantic request and response schemas for the Credit Score API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class CreditPredictionRequest(BaseModel):
    """Input payload supporting both web-friendly fields and raw Kaggle fields."""

    model_config = ConfigDict(
        extra="ignore",
        json_schema_extra={
            "example": {
                "Month": "January",
                "Age": 32,
                "Occupation": "Engineer",
                "Annual_Income": 60000.0,
                "Monthly_Inhand_Salary": 4800.0,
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
                "Outstanding_Debt": 12000.0,
                "Credit_Utilization_Ratio": 30.0,
                "Credit_History_Years": 10,
                "Credit_History_Months_Part": 6,
                "Payment_of_Min_Amount": "No",
                "Total_EMI_per_month": 480.0,
                "Amount_invested_monthly": 240.0,
                "Spent": "High",
                "Value_Payments": "Small",
                "Monthly_Balance": 960.0,
            }
        },
    )

    Month: str | None = Field(default="January", description="Assessment month name")
    Age: int | float | str | None = Field(default=None, description="Customer age (18-100)")
    Occupation: str | None = Field(default=None, description="Customer occupation")

    Annual_Income: int | float | str | None = Field(default=None, description="Annual income")
    Monthly_Inhand_Salary: int | float | str | None = Field(default=None, description="Monthly take-home salary")
    Num_Bank_Accounts: int | float | str | None = Field(default=0, description="Number of bank accounts")
    Num_Credit_Card: int | float | str | None = Field(default=0, description="Number of credit cards")
    Interest_Rate: int | float | str | None = Field(default=None, description="Average interest rate (%)")
    Num_of_Loan: int | float | str | None = Field(default=0, description="Number of loans")
    Type_of_Loan: str | list[str] | None = Field(default=None, description="Loan types string or list")

    Delay_from_due_date: int | float | str | None = Field(default=0, description="Average days delayed from due date")
    Num_of_Delayed_Payment: int | float | str | None = Field(default=0, description="Number of delayed payments")
    Changed_Credit_Limit: int | float | str | None = Field(default=0, description="Percentage change in credit limit")
    Num_Credit_Inquiries: int | float | str | None = Field(default=0, description="Number of credit inquiries")
    Credit_Mix: str | None = Field(default=None, description="Credit mix quality (Good, Standard, Bad)")
    Outstanding_Debt: int | float | str | None = Field(default=0, description="Remaining outstanding debt")
    Credit_Utilization_Ratio: int | float | str | None = Field(default=None, description="Credit utilization ratio (%)")

    # Accepts either Kaggle string ("10 Years and 6 Months") or separate form numbers
    Credit_History_Age: str | None = Field(default=None, description="Raw credit history age string")
    Credit_History_Years: int | None = Field(default=None, ge=0, le=100, description="Credit history years")
    Credit_History_Months_Part: int | None = Field(default=None, ge=0, le=11, description="Credit history extra months")

    Payment_of_Min_Amount: str | None = Field(default=None, description="Pays minimum amount (Yes, No, NM)")
    Total_EMI_per_month: int | float | str | None = Field(default=0, description="Monthly EMI payment")
    Amount_invested_monthly: int | float | str | None = Field(default=0, description="Monthly investment amount")

    # Accepts either Kaggle string ("High_spent_Small_value_payments") or separate dropdowns
    Payment_Behaviour: str | None = Field(default=None, description="Raw payment behaviour string")
    Spent: str | None = Field(default=None, description="Spending level (High, Low)")
    Value_Payments: str | None = Field(default=None, description="Payment value size (Small, Medium, Large)")
    Monthly_Balance: int | float | str | None = Field(default=0, description="Monthly ending balance")

    def to_feature_payload(self) -> dict[str, Any]:
        """Export only populated fields needed by build_raw_dataframe."""
        data = self.model_dump()
        # Keep Credit_History_Age / Payment_Behaviour only if explicitly provided
        if self.Credit_History_Age is None:
            data.pop("Credit_History_Age", None)
        if self.Payment_Behaviour is None:
            data.pop("Payment_Behaviour", None)
        return data


class FinancialSummary(BaseModel):
    """Derived financial ratios returned to explain the prediction."""

    debt_to_income: float | None = None
    emi_to_salary: float | None = None
    investment_to_salary: float | None = None
    balance_to_salary: float | None = None
    loan_type_count: int | None = None
    credit_history_months: float | int | None = None


class CreditPredictionResponse(BaseModel):
    """Prediction response with class probabilities and derived financial summary."""

    request_id: str
    credit_score: str
    confidence: float
    probabilities: dict[str, float]
    financial_summary: FinancialSummary
    model_version: str
    latency_ms: float


class HealthResponse(BaseModel):
    status: str


class ReadyResponse(BaseModel):
    ready: bool
    model_loaded: bool
    model_version: str | None = None
    detail: str | None = None


class SchemaMetadataResponse(BaseModel):
    model_version: str
    classes: list[str]
    loan_vocab: list[str]
    categorical_options: dict[str, list[str]]
    numeric_summary: dict[str, dict[str, float]]
    validation_metrics: dict[str, float]
    top_features: list[dict[str, Any]]
