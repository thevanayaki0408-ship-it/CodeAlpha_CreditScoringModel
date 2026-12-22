import os
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"


def generate_synthetic_credit_data(n_samples: int = 3000, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    age = rng.integers(21, 70, size=n_samples)
    annual_income = np.round(rng.lognormal(mean=10.8, sigma=0.55, size=n_samples), 2)
    monthly_debt = np.round(annual_income / 12.0 * rng.uniform(0.05, 0.75, size=n_samples), 2)
    credit_limit = np.round(annual_income * rng.uniform(0.15, 0.90, size=n_samples), 2)
    credit_balance = np.round(credit_limit * rng.uniform(0.05, 0.98, size=n_samples), 2)
    num_open_accounts = rng.integers(1, 18, size=n_samples)
    num_late_30_59_days = rng.poisson(lam=0.45, size=n_samples)
    num_late_90_plus_days = rng.poisson(lam=0.18, size=n_samples)
    employment_years = np.clip(age - 20 + rng.integers(-5, 3, size=n_samples), 0, 45)
    home_ownership = rng.choice(["RENT", "MORTGAGE", "OWN"], size=n_samples, p=[0.42, 0.40, 0.18])

    utilization = credit_balance / np.maximum(credit_limit, 1.0)
    dti = (monthly_debt * 12.0) / np.maximum(annual_income, 1.0)

    risk_logit = (
        -2.2
        + 2.1 * utilization
        + 1.8 * dti
        + 0.55 * num_late_30_59_days
        + 1.15 * num_late_90_plus_days
        - 0.025 * (age - 21)
        - 0.03 * employment_years
        + np.where(home_ownership == "OWN", -0.25, np.where(home_ownership == "RENT", 0.20, 0.0))
        + rng.normal(0, 0.65, size=n_samples)
    )

    default_prob = 1.0 / (1.0 + np.exp(-risk_logit))
    creditworthy = (rng.uniform(0, 1, size=n_samples) >= default_prob).astype(int)

    return pd.DataFrame(
        {
            "age": age,
            "annual_income": annual_income,
            "monthly_debt": monthly_debt,
            "credit_limit": credit_limit,
            "credit_balance": credit_balance,
            "num_open_accounts": num_open_accounts,
            "num_late_30_59_days": num_late_30_59_days,
            "num_late_90_plus_days": num_late_90_plus_days,
            "employment_years": employment_years,
            "home_ownership": home_ownership,
            "creditworthy": creditworthy,
        }
    )


def load_dataset() -> tuple[pd.DataFrame, str]:
    csv_files = sorted(DATA_DIR.glob("*.csv"))
    if csv_files:
        df = pd.read_csv(csv_files[0])
        possible_targets = [
            "creditworthy",
            "SeriousDlqin2yrs",
            "default.payment.next.month",
            "default payment next month",
            "default",
            "target",
            "loan_status",
        ]
        target_col = next((col for col in possible_targets if col in df.columns), None)
        if target_col is not None:
            y_raw = df[target_col]
            # Normalize delinquency/default targets so 1 = creditworthy, 0 = higher risk if needed
            if target_col in {
                "SeriousDlqin2yrs",
                "default.payment.next.month",
                "default payment next month",
                "default",
            }:
                df[target_col] = (pd.to_numeric(y_raw, errors="coerce") == 0).astype(int)
            elif y_raw.dtype == object:
                df[target_col] = (
                    y_raw.astype(str)
                    .str.lower()
                    .isin(["1", "yes", "approved", "good", "paid"])
                    .astype(int)
                )
            else:
                df[target_col] = (pd.to_numeric(y_raw, errors="coerce") > 0).astype(int)
            print(f"Loaded external dataset: {csv_files[0].name} (target: '{target_col}')")
            return df, target_col
        print(
            f"Found {csv_files[0].name}, but no standard target column matched. Using synthetic financial dataset."
        )

    print("No external CSV in data/. Generating synthetic financial credit dataset...")
    return generate_synthetic_credit_data(), "creditworthy"


def engineer_features(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    engineered = df.copy()

    # Synthetic / general credit schema features
    if {"monthly_debt", "annual_income"}.issubset(engineered.columns):
        engineered["debt_to_income_ratio"] = (engineered["monthly_debt"] * 12.0) / (
            engineered["annual_income"].abs() + 1.0
        )

    if {"credit_balance", "credit_limit"}.issubset(engineered.columns):
        engineered["credit_utilization_ratio"] = engineered["credit_balance"] / (
            engineered["credit_limit"].abs() + 1.0
        )

    late_cols = [
        c
        for c in engineered.columns
        if "late" in c.lower() or "delinquen" in c.lower() or "dpd" in c.lower()
    ]
    if late_cols:
        engineered["total_past_due_events"] = engineered[late_cols].fillna(0).sum(axis=1)

    if {"annual_income", "num_open_accounts"}.issubset(engineered.columns):
        engineered["income_per_account"] = engineered["annual_income"] / (
            engineered["num_open_accounts"].abs() + 1.0
        )

    # Credit card client dataset features (BILL_AMT1..6, PAY_AMT1..6, PAY_0..6, LIMIT_BAL)
    bill_cols = [c for c in engineered.columns if c.startswith("BILL_AMT")]
    pay_amt_cols = [c for c in engineered.columns if c.startswith("PAY_AMT")]
    pay_status_cols = [c for c in engineered.columns if c.startswith("PAY_") and not c.startswith("PAY_AMT")]

    if bill_cols:
        bills = engineered[bill_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
        engineered["total_billed_6m"] = bills.sum(axis=1)
        engineered["avg_billed_6m"] = bills.mean(axis=1)

    if pay_amt_cols:
        payments = engineered[pay_amt_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
        engineered["total_paid_6m"] = payments.sum(axis=1)
        engineered["avg_paid_6m"] = payments.mean(axis=1)

    if bill_cols and pay_amt_cols:
        engineered["payment_to_bill_ratio_6m"] = engineered["total_paid_6m"] / (
            engineered["total_billed_6m"].abs() + 1.0
        )

    if bill_cols and "LIMIT_BAL" in engineered.columns:
        limit_bal = pd.to_numeric(engineered["LIMIT_BAL"], errors="coerce").fillna(0).abs()
        engineered["avg_credit_utilization_6m"] = engineered["avg_billed_6m"] / (limit_bal + 1.0)

    if pay_status_cols:
        statuses = engineered[pay_status_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
        engineered["months_delayed_6m"] = (statuses > 0).sum(axis=1)
        engineered["max_delay_months_6m"] = statuses.clip(lower=0).max(axis=1)

    id_cols = [c for c in engineered.columns if c.lower() in {"id", "unnamed: 0", "customer_id"}]
    engineered = engineered.drop(columns=id_cols + [target_col], errors="ignore")
    engineered[target_col] = df[target_col]
    return engineered


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ]
    )


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    raw_df, target_col = load_dataset()
    df = engineer_features(raw_df, target_col)

    X = df.drop(columns=[target_col])
    y = df[target_col].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = build_preprocessor(X_train)

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6, min_samples_leaf=20, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
    }

    results = []
    fitted_pipelines = {}

    plt.figure(figsize=(8, 6))

    for name, clf in models.items():
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", clf)])
        pipe.fit(X_train, y_train)
        fitted_pipelines[name] = pipe

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_test, y_prob)

        results.append(
            {
                "Model": name,
                "Precision": round(precision, 4),
                "Recall": round(recall, 4),
                "F1-Score": round(f1, 4),
                "ROC-AUC": round(roc_auc, 4),
            }
        )

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc:.3f})")

    results_df = pd.DataFrame(results).sort_values(by="ROC-AUC", ascending=False)
    print("\n=== Model Evaluation Comparison (Positive Class = Creditworthy) ===")
    print(results_df.to_string(index=False))

    best_model_name = results_df.iloc[0]["Model"]
    best_pipeline = fitted_pipelines[best_model_name]
    print(f"\nBest Model by ROC-AUC: {best_model_name}")
    print("\nDetailed Classification Report (Best Model):")
    print(classification_report(y_test, best_pipeline.predict(X_test), digits=4))

    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Baseline")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Credit Scoring Model — ROC Curves")
    plt.legend(loc="lower right")
    plt.tight_layout()
    roc_path = OUTPUT_DIR / "roc_curves.png"
    plt.savefig(roc_path, dpi=150)
    plt.close()

    model_path = OUTPUT_DIR / "best_credit_model.joblib"
    joblib.dump(best_pipeline, model_path)
    results_df.to_csv(OUTPUT_DIR / "model_metrics.csv", index=False)

    if {"age", "annual_income", "monthly_debt"}.issubset(X_test.columns):
        sample_applicant = pd.DataFrame(
            [
                {
                    "age": 34,
                    "annual_income": 78000.0,
                    "monthly_debt": 1100.0,
                    "credit_limit": 25000.0,
                    "credit_balance": 5200.0,
                    "num_open_accounts": 5,
                    "num_late_30_59_days": 0,
                    "num_late_90_plus_days": 0,
                    "employment_years": 8,
                    "home_ownership": "MORTGAGE",
                }
            ]
        )
        sample_eng = engineer_features(
            sample_applicant.assign(**{target_col: 1}), target_col
        ).drop(columns=[target_col])
        prob_creditworthy = best_pipeline.predict_proba(sample_eng)[0, 1]
        print(f"\nSample Applicant Creditworthiness Probability: {prob_creditworthy:.2%}")

    print(f"\nSaved ROC plot to: {roc_path}")
    print(f"Saved best model to: {model_path}")
    print(f"Saved metrics table to: {OUTPUT_DIR / 'model_metrics.csv'}")


if __name__ == "__main__":
    main()