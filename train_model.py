# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ## 1. Imports and Config

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-06-30T01:46:57.471779Z","iopub.execute_input":"2026-06-30T01:46:57.47206Z","iopub.status.idle":"2026-06-30T01:47:01.866132Z","shell.execute_reply.started":"2026-06-30T01:46:57.472029Z","shell.execute_reply":"2026-06-30T01:47:01.86528Z"}}
import re
import json
import zipfile
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.io as pio

pio.renderers.default = "kaggle"
%matplotlib inline

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ## 2. Load Train / Test

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-06-30T01:47:01.867134Z","iopub.execute_input":"2026-06-30T01:47:01.867524Z","iopub.status.idle":"2026-06-30T01:47:03.379056Z","shell.execute_reply.started":"2026-06-30T01:47:01.867489Z","shell.execute_reply":"2026-06-30T01:47:03.378145Z"}}
train = pd.read_csv('/kaggle/input/credit-score-classification/train.csv')
test  = pd.read_csv('/kaggle/input/credit-score-classification/test.csv')

train.drop_duplicates(inplace=True)
test.drop_duplicates(inplace=True)

print("Train shape:", train.shape)
print("Test  shape:", test.shape)
train.head()

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ## 3. Quick EDA

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-06-30T01:47:03.381244Z","iopub.execute_input":"2026-06-30T01:47:03.381891Z","iopub.status.idle":"2026-06-30T01:47:03.490719Z","shell.execute_reply.started":"2026-06-30T01:47:03.381865Z","shell.execute_reply":"2026-06-30T01:47:03.490033Z"}}
train.info()

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-06-30T01:47:03.491564Z","iopub.execute_input":"2026-06-30T01:47:03.491879Z","iopub.status.idle":"2026-06-30T01:47:03.593147Z","shell.execute_reply.started":"2026-06-30T01:47:03.491856Z","shell.execute_reply":"2026-06-30T01:47:03.592377Z"}}
print('Percentages of null values (top 10):')
((train.isnull().sum().sort_values(ascending=False) * 100) / train.shape[0]).head(10)

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-06-30T01:47:03.594337Z","iopub.execute_input":"2026-06-30T01:47:03.594743Z","iopub.status.idle":"2026-06-30T01:47:03.700796Z","shell.execute_reply.started":"2026-06-30T01:47:03.594716Z","shell.execute_reply":"2026-06-30T01:47:03.700095Z"}}
target_counts = train['Credit_Score'].value_counts()
fig = go.Figure(data=[go.Pie(
    labels=target_counts.index, values=target_counts.values,
    textinfo='label+percent', insidetextorientation='radial'
)])
fig.update_layout(height=350, width=400, title='Target Distribution',
                  title_font_color='darkblue', title_font_size=20)
fig.show()

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-06-30T01:47:03.701673Z","iopub.execute_input":"2026-06-30T01:47:03.701959Z","iopub.status.idle":"2026-06-30T01:47:04.118757Z","shell.execute_reply.started":"2026-06-30T01:47:03.701935Z","shell.execute_reply":"2026-06-30T01:47:04.117957Z"}}
X_eda = train.drop(['Credit_Score', 'ID', 'Customer_ID'], axis=1)
ForPie = [col for col, val in X_eda.nunique().items() if 2 < val <= 16]

if ForPie:
    fig = make_subplots(rows=1, cols=len(ForPie), subplot_titles=ForPie,
                        specs=[[{'type': 'domain'}] * len(ForPie)])
    for i, col in enumerate(ForPie, start=1):
        vc = X_eda[col].value_counts()
        fig.add_trace(go.Pie(labels=vc.index, values=vc.values,
                             textinfo='label+percent', insidetextorientation='radial'),
                      row=1, col=i)
    fig.update_layout(height=400, width=470 * len(ForPie),
                      title='Categorical Feature Distributions',
                      title_font_color='darkblue', title_font_size=18)
    fig.show()

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ---
# ## 4. Data Cleaning Functions

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-06-30T01:49:26.177057Z","iopub.execute_input":"2026-06-30T01:49:26.177653Z","iopub.status.idle":"2026-06-30T01:49:26.204101Z","shell.execute_reply.started":"2026-06-30T01:49:26.177627Z","shell.execute_reply":"2026-06-30T01:49:26.203088Z"}}
def clean_numeric_string(x):
    """Robust numeric cleaning: handles __10000__, !@9#%8, NM, etc."""
    if pd.isna(x):
        return np.nan
    s = str(x).strip()
    invalid = ["", "_", "__", "___", "_______", "nan", "None", "NA", "NM", "!@9#%8"]
    if s in invalid:
        return np.nan
    s = s.replace("_", "").replace(",", "").replace(" ", "")
    s = re.sub(r"[^0-9.\-]", "", s)
    if s in ["", "-", ".", "-."]:
        return np.nan
    return pd.to_numeric(s, errors='coerce')


def clean_categorical(x):
    """Replace garbage categorical values with __MISSING__."""
    if pd.isna(x):
        return "__MISSING__"
    s = str(x).strip()
    if s in ["", "_", "__", "___", "_______", "!@9#%8", "nan", "None", "NA", "NM"]:
        return "__MISSING__"
    return s


def parse_credit_history_age(x):
    """Parse '22 Years and 3 Months' -> 267 months. No row dropped."""
    if pd.isna(x):
        return np.nan
    s = str(x)
    year_match  = re.search(r"(\d+)\s*Years?", s)
    month_match = re.search(r"(\d+)\s*Months?", s)
    years  = int(year_match.group(1))  if year_match  else 0
    months = int(month_match.group(1)) if month_match else 0
    total = years * 12 + months
    return total if total > 0 else np.nan


def process_payment_behaviour(df):
    """Split 'High_spent_Small_value_payments' -> Spent + Value_Payments."""
    df = df.copy()
    pb = df["Payment_Behaviour"].replace("!@9#%8", np.nan)
    split = pb.where(pb.notna(), "").astype(str).str.split("_", expand=True)
    df["Spent"]          = split[0] if 0 in split.columns else np.nan
    df["Value_Payments"] = split[2] if 2 in split.columns else np.nan
    df.loc[pb.isna(), ["Spent", "Value_Payments"]] = np.nan
    df.drop(columns=["Payment_Behaviour"], inplace=True)
    return df


def normalize_loan_list(x):
    """Normalize a Type_of_Loan string into a list of loan types."""
    if pd.isna(x):
        return []
    s = str(x).strip()
    if s in ["", "_", "__", "_______", "nan", "None", "Not Specified"]:
        return []
    s = s.replace(" and ", ", ")
    parts = [p.strip() for p in s.split(",")]
    loans = []
    for p in parts:
        p = re.sub(r"\s+", " ", p)
        if p and p != "Not Specified":
            loans.append(p)
    return loans


def fit_loan_vocab(train_df):
    """Build sorted vocab of loan types from training data only."""
    vocab = set()
    for x in train_df["Type_of_Loan"]:
        vocab.update(normalize_loan_list(x))
    return sorted(vocab)


def add_loan_features(df, loan_vocab):
    """Add loan_type_count + multi-hot columns for each loan type."""
    df = df.copy()
    loan_lists = df["Type_of_Loan"].apply(normalize_loan_list)
    df["loan_type_count"] = loan_lists.apply(len)
    for loan in loan_vocab:
        col = "loan_" + re.sub(r"[^A-Za-z0-9]+", "_", loan).strip("_")
        df[col] = loan_lists.apply(lambda xs: int(loan in xs))
    df.drop(columns=["Type_of_Loan"], inplace=True)
    return df


def safe_divide(a, b):
    """Divide avoiding division by zero."""
    a_num = pd.to_numeric(a, errors="coerce")
    b_num = pd.to_numeric(b, errors="coerce")
    return a_num / (b_num.replace(0, np.nan) + 1e-6)


def add_financial_features(df):
    """Create domain-specific financial ratio features."""
    df = df.copy()
    df["debt_to_income"]            = safe_divide(df["Outstanding_Debt"], df["Annual_Income"])
    df["emi_to_salary"]             = safe_divide(df["Total_EMI_per_month"], df["Monthly_Inhand_Salary"])
    df["investment_to_salary"]      = safe_divide(df["Amount_invested_monthly"], df["Monthly_Inhand_Salary"])
    df["balance_to_salary"]         = safe_divide(df["Monthly_Balance"], df["Monthly_Inhand_Salary"])
    df["cards_per_bank_account"]    = safe_divide(df["Num_Credit_Card"], df["Num_Bank_Accounts"])
    df["delayed_payments_per_loan"] = safe_divide(df["Num_of_Delayed_Payment"], df["Num_of_Loan"])
    credit_accounts = (
        pd.to_numeric(df["Num_Bank_Accounts"], errors="coerce")
        + pd.to_numeric(df["Num_Credit_Card"], errors="coerce")
    )
    df["inquiries_per_credit_account"] = safe_divide(df["Num_Credit_Inquiries"], credit_accounts)
    df["debt_per_credit_account"]      = safe_divide(df["Outstanding_Debt"], credit_accounts)
    skewed_cols = [
        "Annual_Income", "Monthly_Inhand_Salary", "Outstanding_Debt",
        "Total_EMI_per_month", "Amount_invested_monthly", "Monthly_Balance",
    ]
    for col in skewed_cols:
        if col in df.columns:
            col_num = pd.to_numeric(df[col], errors="coerce")
            df[f"log1p_{col}"] = np.log1p(col_num.clip(lower=0))
    return df

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ---
# ## 5. Feature Engineering Functions

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-06-30T01:49:26.206958Z","iopub.execute_input":"2026-06-30T01:49:26.207413Z","iopub.status.idle":"2026-06-30T01:49:26.22173Z","shell.execute_reply.started":"2026-06-30T01:49:26.207376Z","shell.execute_reply":"2026-06-30T01:49:26.22099Z"}}
month_map = {
    "January": 1, "February": 2, "March": 3, "April": 4,
    "May": 5, "June": 6, "July": 7, "August": 8,
    "September": 9, "October": 10, "November": 11, "December": 12,
}

NUMERIC_LIKE_COLS = [
    "Age", "Annual_Income", "Monthly_Inhand_Salary",
    "Num_Bank_Accounts", "Num_Credit_Card", "Interest_Rate",
    "Num_of_Loan", "Delay_from_due_date", "Num_of_Delayed_Payment",
    "Changed_Credit_Limit", "Num_Credit_Inquiries",
    "Outstanding_Debt", "Credit_Utilization_Ratio",
    "Total_EMI_per_month", "Amount_invested_monthly", "Monthly_Balance",
]

RAW_CAT_COLS = [
    "Occupation", "Credit_Mix", "Payment_of_Min_Amount", "Month",
]

def engineer_features(df, loan_vocab=None, is_train=True):
    """Full feature engineering pipeline applied to train or test."""
    df = df.copy()

    # --- Numeric cleaning (BEFORE identifying cat_cols) ---
    for col in NUMERIC_LIKE_COLS:
        if col in df.columns:
            df[col] = df[col].apply(clean_numeric_string)

    # --- Age outlier -> NaN (not dropped) ---
    if "Age" in df.columns:
        df.loc[(df["Age"] < 18) | (df["Age"] > 100), "Age"] = np.nan

    # --- Categorical cleaning ---
    for col in RAW_CAT_COLS:
        if col in df.columns:
            df[col] = df[col].apply(clean_categorical)

    # --- Month -> Month_Num ---
    if "Month" in df.columns:
        df["Month_Num"] = df["Month"].map(month_map)

    # --- Payment_Behaviour ---
    if "Payment_Behaviour" in df.columns:
        df = process_payment_behaviour(df)
        df["Spent"] = df["Spent"].apply(clean_categorical)
        df["Value_Payments"] = df["Value_Payments"].apply(clean_categorical)

    # --- Credit_History_Age -> months (no row dropped) ---
    if "Credit_History_Age" in df.columns:
        df["Credit_History_Months"] = df["Credit_History_Age"].apply(parse_credit_history_age)
        df.drop(columns=["Credit_History_Age"], inplace=True)

    # --- Type_of_Loan -> multi-hot ---
    if "Type_of_Loan" in df.columns:
        if loan_vocab is None and is_train:
            loan_vocab = fit_loan_vocab(df)
        df = add_loan_features(df, loan_vocab if loan_vocab else [])

    # --- Financial ratio features ---
    df = add_financial_features(df)

    return df

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ---
# ## 6. Preprocess Train / Test

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-06-30T01:49:26.2226Z","iopub.execute_input":"2026-06-30T01:49:26.222972Z","iopub.status.idle":"2026-06-30T01:49:55.736838Z","shell.execute_reply.started":"2026-06-30T01:49:26.22295Z","shell.execute_reply":"2026-06-30T01:49:55.736008Z"}}
_id_and_target_cols = ["ID", "Customer_ID", "Name", "SSN", "Credit_Score"]
raw_feature_cols = [c for c in test.columns if c not in _id_and_target_cols]
raw_test_samples = test[raw_feature_cols].head(5).copy()

loan_vocab = fit_loan_vocab(train)
print("Loan vocab:", loan_vocab)

train = engineer_features(train, loan_vocab=loan_vocab, is_train=True)
test  = engineer_features(test,  loan_vocab=loan_vocab, is_train=False)

print("Train shape after FE:", train.shape)
print("Test  shape after FE:", test.shape)
print(f"Expected test rows: 50000, Actual: {test.shape[0]}")

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ---
# ## 7. Leakage-Aware Split by Customer_ID

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-06-30T01:49:55.737899Z","iopub.execute_input":"2026-06-30T01:49:55.73826Z","iopub.status.idle":"2026-06-30T01:49:59.759356Z","shell.execute_reply.started":"2026-06-30T01:49:55.738223Z","shell.execute_reply":"2026-06-30T01:49:59.758706Z"}}
from sklearn.model_selection import StratifiedGroupKFold

TARGET = "Credit_Score"
GROUP  = "Customer_ID"

y = train[TARGET]
groups = train[GROUP]

sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
train_idx, valid_idx = next(sgkf.split(train, y, groups))

train_fold = train.iloc[train_idx].copy()
valid_fold = train.iloc[valid_idx].copy()

print("Train fold:", train_fold.shape)
print("Valid fold:", valid_fold.shape)
print("Overlap customers:",
      set(train_fold[GROUP]).intersection(set(valid_fold[GROUP])))

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-06-30T01:49:59.76035Z","iopub.execute_input":"2026-06-30T01:49:59.760702Z","iopub.status.idle":"2026-06-30T01:49:59.815511Z","shell.execute_reply.started":"2026-06-30T01:49:59.760672Z","shell.execute_reply":"2026-06-30T01:49:59.814743Z"}}
drop_cols = ["ID", "Customer_ID", "Name", "SSN", "Credit_Score"]

X_train = train_fold.drop(columns=[c for c in drop_cols if c in train_fold.columns])
y_train = train_fold[TARGET]

X_valid = valid_fold.drop(columns=[c for c in drop_cols if c in valid_fold.columns])
y_valid = valid_fold[TARGET]

X_test  = test.drop(columns=[c for c in ["ID", "Customer_ID", "Name", "SSN", "Credit_Score"]
                             if c in test.columns])

# CRITICAL: identify cat_cols BEFORE any preprocessing, from raw X_train
cat_cols = X_train.select_dtypes('object').columns.tolist()
num_cols = X_train.select_dtypes(include=['float64', 'int64', 'Int64']).columns.tolist()

print("X_train:", X_train.shape, "| X_valid:", X_valid.shape, "| X_test:", X_test.shape)
print("Categorical cols:", cat_cols)
print("Numerical cols:", num_cols)

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ---
# ## 8. Evaluation Helper & Baseline CatBoost

# %% [code] {"jupyter":{"outputs_hidden":false}}
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from catboost import CatBoostClassifier

def evaluate_credit_model(model, X, y, model_name="Model"):
    """Comprehensive evaluation with macro F1, weighted F1, Poor recall."""
    pred = model.predict(X)
    if hasattr(pred, "reshape"):
        pred = pred.reshape(-1)
    print(f"=== {model_name} ===")
    print("Accuracy:", round(accuracy_score(y, pred), 4))
    print("Macro F1:", round(f1_score(y, pred, average="macro"), 4))
    print("Weighted F1:", round(f1_score(y, pred, average="weighted"), 4))
    print("\nClassification Report:")
    print(classification_report(y, pred, digits=4))
    labels = sorted(y.unique())
    cm = confusion_matrix(y, pred, labels=labels)
    cm_df = pd.DataFrame(cm,
                         index=[f"true_{x}" for x in labels],
                         columns=[f"pred_{x}" for x in labels])
    print("Confusion Matrix:")
    display(cm_df)
    if "Poor" in labels:
        poor_idx = labels.index("Poor")
        poor_recall = cm[poor_idx, poor_idx] / cm[poor_idx, :].sum()
        print(f"Poor Recall: {poor_recall:.4f}")
    return f1_score(y, pred, average="macro")

# CatBoost uses RAW X_train/X_valid (with object columns) + cat_features indices
cat_features_indices = [X_train.columns.get_loc(c) for c in cat_cols]

catboost_model = CatBoostClassifier(
    loss_function="MultiClass",
    eval_metric="TotalF1",
    iterations=2000,
    learning_rate=0.04,
    depth=6,
    l2_leaf_reg=8,
    random_seed=42,
    verbose=200,
    early_stopping_rounds=150,
    allow_writing_files=False
)

catboost_model.fit(
    X_train, y_train,
    cat_features=cat_features_indices,
    eval_set=(X_valid, y_valid),
    use_best_model=True
)

cb_macro_f1 = evaluate_credit_model(catboost_model, X_valid, y_valid, "CatBoost")

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ---
# ## 9. Detailed Evaluation of CatBoost

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-06-30T01:57:12.549865Z","iopub.execute_input":"2026-06-30T01:57:12.550489Z","iopub.status.idle":"2026-06-30T01:57:13.433711Z","shell.execute_reply.started":"2026-06-30T01:57:12.550466Z","shell.execute_reply":"2026-06-30T01:57:13.432916Z"}}
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.preprocessing import label_binarize

y_pred_proba = catboost_model.predict_proba(X_valid)
classes = catboost_model.classes_
y_valid_bin = label_binarize(y_valid, classes=classes)

fig, ax = plt.subplots(1, 2, figsize=(15, 5))

sns.heatmap(confusion_matrix(y_valid, catboost_model.predict(X_valid).reshape(-1), labels=classes),
            annot=True, fmt='d', ax=ax[0], xticklabels=classes, yticklabels=classes)
ax[0].set_title('Confusion Matrix — CatBoost')
ax[0].set_xlabel('Predicted')
ax[0].set_ylabel('Actual')

colors = ['blue', 'orange', 'green']
for i, cls in enumerate(classes):
    fpr, tpr, _ = roc_curve(y_valid_bin[:, i], y_pred_proba[:, i])
    auc_score = roc_auc_score(y_valid_bin[:, i], y_pred_proba[:, i])
    ax[1].plot(fpr, tpr, label=f'{cls} AUC={auc_score:.3f}', color=colors[i], lw=2)
ax[1].plot([0, 1], [0, 1], '--', color='gray')
ax[1].set_xlabel('False Positive Rate')
ax[1].set_ylabel('True Positive Rate')
ax[1].set_title('ROC Curves')
ax[1].legend()
ax[1].grid()
plt.tight_layout()
plt.show()

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ---
# ## 10. Hyperparameter Tuning (Optuna)

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-06-30T01:57:13.434687Z","iopub.execute_input":"2026-06-30T01:57:13.434976Z","iopub.status.idle":"2026-06-30T02:29:17.392158Z","shell.execute_reply.started":"2026-06-30T01:57:13.434946Z","shell.execute_reply":"2026-06-30T02:29:17.391278Z"}}
import optuna
from catboost import CatBoostClassifier
optuna.logging.set_verbosity(optuna.logging.WARNING)

def objective(trial):
    params = {
        "loss_function": "MultiClass",
        "eval_metric": "TotalF1",
        "iterations": trial.suggest_int("iterations", 300, 1000, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "depth": trial.suggest_int("depth", 4, 8),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 15.0),
        "random_strength": trial.suggest_float("random_strength", 0.0, 3.0),
        "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 2.0),
        "auto_class_weights": "Balanced",
        "random_seed": 42,
        "verbose": False,
        "allow_writing_files": False,
    }
    model = CatBoostClassifier(**params)
    model.fit(X_train, y_train, cat_features=cat_features_indices, verbose=False)
    pred = model.predict(X_valid).reshape(-1)
    return f1_score(y_valid, pred, average="macro")

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=30, timeout=1800, show_progress_bar=True)

print(f"\nBest Macro F1: {study.best_value:.4f}")
print(f"Best params: {study.best_params}")

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-06-30T02:29:17.39338Z","iopub.execute_input":"2026-06-30T02:29:17.393705Z","iopub.status.idle":"2026-06-30T02:34:37.017662Z","shell.execute_reply.started":"2026-06-30T02:29:17.393673Z","shell.execute_reply":"2026-06-30T02:34:37.016757Z"}}
best_params = study.best_params
best_params.update({
    "loss_function": "MultiClass",
    "eval_metric": "TotalF1",
    "auto_class_weights": "Balanced",
    "random_seed": 42,
    "verbose": 200,
    "allow_writing_files": False,
})

tuned_model = CatBoostClassifier(**best_params)
tuned_model.fit(X_train, y_train, cat_features=cat_features_indices, verbose=200)

tuned_macro_f1 = evaluate_credit_model(tuned_model, X_valid, y_valid, "Tuned CatBoost")

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ---
# ## 11. Feature Importance / Interpretability

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-06-30T02:34:37.019761Z","iopub.execute_input":"2026-06-30T02:34:37.020489Z","iopub.status.idle":"2026-06-30T02:34:37.396256Z","shell.execute_reply.started":"2026-06-30T02:34:37.020461Z","shell.execute_reply":"2026-06-30T02:34:37.39563Z"}}
importance_df = pd.DataFrame({
    "feature": X_train.columns,
    "importance": tuned_model.get_feature_importance()
}).sort_values("importance", ascending=False)

top = importance_df.head(30)

plt.figure(figsize=(8, 10))
plt.barh(top["feature"][::-1], top["importance"][::-1])
plt.title("Top 30 Feature Importance (Tuned CatBoost)")
plt.xlabel("Importance")
plt.tight_layout()
plt.show()

display(importance_df.head(20))

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-06-30T02:34:37.397297Z","iopub.execute_input":"2026-06-30T02:34:37.397611Z","iopub.status.idle":"2026-06-30T02:34:37.403591Z","shell.execute_reply.started":"2026-06-30T02:34:37.397562Z","shell.execute_reply":"2026-06-30T02:34:37.402821Z"}}
top_features = importance_df.head(10)["feature"].tolist()
leak_cols = ["ID", "Customer_ID", "Name", "SSN"]
for col in leak_cols:
    if col in top_features:
        print(f"WARNING: {col} is in top features — possible leakage!")
print("Top 10 features:", top_features)

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ---
# ## 12. Final Training on Full Train Data

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-06-30T02:34:37.404747Z","iopub.execute_input":"2026-06-30T02:34:37.405046Z","iopub.status.idle":"2026-06-30T02:41:15.604099Z","shell.execute_reply.started":"2026-06-30T02:34:37.405017Z","shell.execute_reply":"2026-06-30T02:41:15.603383Z"}}
X_full = train.drop(columns=[c for c in drop_cols if c in train.columns])
y_full = train[TARGET]

X_test_final = test.drop(columns=[c for c in ["ID", "Customer_ID", "Name", "SSN", "Credit_Score"]
                                  if c in test.columns])
X_test_final = X_test_final[X_full.columns]

cat_cols_full = X_full.select_dtypes('object').columns.tolist()
num_cols_full = X_full.select_dtypes(include=['float64', 'int64', 'Int64']).columns.tolist()
cat_idx_full  = [X_full.columns.get_loc(c) for c in cat_cols_full]

print(f"X_full: {X_full.shape} | X_test_final: {X_test_final.shape}")
print(f"Categorical cols for CatBoost: {cat_cols_full}")

# Retrain tuned CatBoost on full data (CatBoost handles categoricals natively)
final_model = CatBoostClassifier(**best_params)
final_model.fit(X_full, y_full, cat_features=cat_idx_full, verbose=200)

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ---
# ## 13. Prediction & Submission

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-06-30T02:41:15.605274Z","iopub.execute_input":"2026-06-30T02:41:15.605954Z","iopub.status.idle":"2026-06-30T02:41:15.893935Z","shell.execute_reply.started":"2026-06-30T02:41:15.60593Z","shell.execute_reply":"2026-06-30T02:41:15.893308Z"}}
prediction = final_model.predict(X_test_final).reshape(-1)

submission = pd.DataFrame({
    "ID": test["ID"].values,
    "Credit_Score": prediction
})

print(f"Test shape: {test.shape[0]}")
print(f"X_test shape: {X_test_final.shape[0]}")
print(f"Predictions: {len(prediction)}")
print(f"Submission shape: {submission.shape}")

assert len(prediction) == 50000, f"Expected 50000 predictions, got {len(prediction)}"

submission.to_csv("submission.csv", index=False)
print("\nPredictions saved!")
print(submission["Credit_Score"].value_counts())
submission.head()

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ---
# ## 14. Export Production Deployment Artifacts

# %% [code] {"jupyter":{"outputs_hidden":false}}
output_root = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
artifact_dir = output_root / "deploy_artifacts"
artifact_dir.mkdir(parents=True, exist_ok=True)

# 1. Save CatBoost native binary model
model_path = artifact_dir / "credit_score_catboost.cbm"
final_model.save_model(str(model_path))

# 2. Collect feature stats & valid UI options from training data
categorical_options = {}
for col in cat_cols_full:
    vals = sorted(
        str(v) for v in X_full[col].dropna().unique()
        if str(v) != "__MISSING__"
    )
    categorical_options[col] = vals

numeric_summary = {}
for col in NUMERIC_LIKE_COLS:
    if col in X_full.columns:
        s = pd.to_numeric(X_full[col], errors="coerce").dropna()
        if not s.empty:
            numeric_summary[col] = {
                "min": round(float(s.min()), 4),
                "p5": round(float(s.quantile(0.05)), 4),
                "median": round(float(s.median()), 4),
                "p95": round(float(s.quantile(0.95)), 4),
                "max": round(float(s.max()), 4),
            }

def _to_json_value(v):
    if pd.isna(v):
        return None
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    return v

# 3. Save metadata required for zero-skew serving
classes = [str(c) for c in final_model.classes_]
metadata = {
    "model_version": "1.0.0",
    "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    "model_type": "CatBoostClassifier",
    "model_file": model_path.name,
    "classes": classes,
    "raw_feature_columns": raw_feature_cols,
    "numeric_like_columns": NUMERIC_LIKE_COLS,
    "raw_categorical_columns": RAW_CAT_COLS,
    "feature_columns": X_full.columns.tolist(),
    "cat_cols": cat_cols_full,
    "num_cols": num_cols_full,
    "cat_idx": cat_idx_full,
    "loan_vocab": loan_vocab,
    "month_map": month_map,
    "categorical_options": categorical_options,
    "numeric_summary": numeric_summary,
    "best_params": {k: _to_json_value(v) for k, v in best_params.items()},
    "validation_metrics": {
        "catboost_baseline_macro_f1": round(float(cb_macro_f1), 6),
        "tuned_catboost_macro_f1": round(float(tuned_macro_f1), 6),
        "optuna_best_macro_f1": round(float(study.best_value), 6),
    },
    "top_features": [
        {"feature": str(row["feature"]), "importance": round(float(row["importance"]), 4)}
        for _, row in importance_df.head(20).iterrows()
    ],
}

metadata_path = artifact_dir / "model_metadata.json"
with open(metadata_path, "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2, ensure_ascii=False)

# 4. Save sample inputs + expected predictions & run single-row parity check
loaded_model = CatBoostClassifier()
loaded_model.load_model(str(model_path))

sample_records = []
sample_probas = final_model.predict_proba(X_test_final.iloc[:len(raw_test_samples)])
sample_preds = final_model.predict(X_test_final.iloc[:len(raw_test_samples)]).reshape(-1)

for i in range(len(raw_test_samples)):
    row_raw = raw_test_samples.iloc[[i]].copy()
    single_fe = engineer_features(row_raw, loan_vocab=loan_vocab, is_train=False)
    single_fe = single_fe[X_full.columns]

    loaded_proba = loaded_model.predict_proba(single_fe)[0]
    assert np.allclose(loaded_proba, sample_probas[i], atol=1e-6), (
        f"Parity check failed on sample row {i}"
    )

    sample_records.append({
        "raw_input": {k: _to_json_value(v) for k, v in raw_test_samples.iloc[i].to_dict().items()},
        "expected_prediction": str(sample_preds[i]),
        "expected_probabilities": {
            cls: round(float(prob), 6) for cls, prob in zip(classes, sample_probas[i])
        },
    })

# Edge-case smoke check (all missing Payment_Behaviour & Type_of_Loan on 1 row)
edge_row = raw_test_samples.iloc[[0]].copy()
edge_row["Payment_Behaviour"] = None
edge_row["Type_of_Loan"] = None
edge_fe = engineer_features(edge_row, loan_vocab=loan_vocab, is_train=False)[X_full.columns]
_ = loaded_model.predict_proba(edge_fe)

samples_path = artifact_dir / "sample_inputs.json"
with open(samples_path, "w", encoding="utf-8") as f:
    json.dump(sample_records, f, indent=2, ensure_ascii=False)

# 5. Bundle everything into a single zip for easy download from Kaggle Output
zip_path = output_root / "deploy_artifacts.zip"
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for file_path in [model_path, metadata_path, samples_path]:
        zf.write(file_path, arcname=file_path.name)

print("Deployment artifacts exported successfully!")
print(f"  - Model:    {model_path} ({model_path.stat().st_size / 1024:.1f} KB)")
print(f"  - Metadata: {metadata_path}")
print(f"  - Samples:  {samples_path}")
print(f"  - Zip:      {zip_path} ({zip_path.stat().st_size / 1024:.1f} KB)")
print("Single-row parity check & missing-field smoke test PASSED.")

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# ---
# ## 15. Conclusion

# %% [markdown] {"jupyter":{"outputs_hidden":false}}
# **Key improvements over the original notebook:**
# #
# 1. **No test row loss** — `Credit_History_Age` is parsed without `dropna`; Age outliers are set to NaN (imputed by CatBoost).
# 2. **Leakage-aware validation** — `StratifiedGroupKFold` ensures no Customer_ID overlap between train/valid.
# 3. **Robust cleaning** — `clean_numeric_string` handles `__10000__`, `!@9#%8`, `NM`, etc.
# 4. **Richer features** — `Type_of_Loan` multi-hot, financial ratios (debt_to_income, emi_to_salary, ...), `log1p` transforms.
# 5. **Better imbalance handling** — `auto_class_weights="Balanced"` in CatBoost instead of SMOTE on encoded categoricals.
# 6. **CatBoost + Optuna tuning** — Native categorical support without manual encoding + Optuna hyperparameter search.
# 7. **Proper evaluation** — Macro F1, Weighted F1, Poor Recall, confusion matrix, ROC curves.
# 8. **Interpretability** — Feature importance with sanity check against identifier leakage.
# #
# **Results summary:** Tuned CatBoost trained on the full dataset and exported with deployment artifacts (`credit_score_catboost.cbm`, `model_metadata.json`, `sample_inputs.json`).