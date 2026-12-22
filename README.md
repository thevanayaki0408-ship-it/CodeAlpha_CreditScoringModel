# CodeAlpha_CreditScoringModel
# Credit Scoring Model — CodeAlpha ML Internship (Task 1)

## Overview
This repository implements a supervised machine learning pipeline to predict an applicant's creditworthiness using credit limit capacity, 6-month billing and repayment history, credit utilization, and delinquency indicators[cite: 1]. When a supported CSV dataset (such as `default_of_credit_card_clients.csv` with target `default payment next month`) is present in `data/`, the pipeline trains on that dataset; otherwise, it falls back to a synthetic financial credit dataset.

## Repository Structure
```text
CodeAlpha_CreditScoringModel/
├── data/
│   └── default_of_credit_card_clients.csv
├── outputs/
│   ├── best_credit_model.joblib
│   ├── model_metrics.csv
│   └── roc_curves.png
├── src/
│   └── train_credit_model.py
├── README.md
└── requirements.txt
```
## Dataset
- **Primary Source:** Default of Credit Card Clients dataset (UCI Machine Learning Repository / Kaggle credit card default schema), targeting `default payment next month` (normalized so `0` = no default / creditworthy `1`, and `1` = default / higher risk `0`).
- **Note:** Local `.venv/` virtual environment files are intentionally excluded from version control; recreate the environment using `requirements.txt`.

## Features & Methodology
- **Feature Engineering:** Computes 6-month billed totals and averages (`total_billed_6m`, `avg_billed_6m`), 6-month payment totals and averages (`total_paid_6m`, `avg_paid_6m`), payment-to-bill ratio (`payment_to_bill_ratio_6m`), average credit utilization relative to `LIMIT_BAL` (`avg_credit_utilization_6m`), and delinquency summary features (`months_delayed_6m`, `max_delay_months_6m`), plus general credit ratios when applicable[cite: 1].
- **Preprocessing:** `ColumnTransformer` and `Pipeline` with median imputation + `StandardScaler` for numerical features and most-frequent imputation + `OneHotEncoder` for categorical features.
- **Models Evaluated:** Logistic Regression, Decision Tree Classifier, and Random Forest Classifier (class-balanced with a stratified 80/20 train-test split)[cite: 1].
- **Evaluation Metrics:** Precision, Recall, F1-Score, and ROC-AUC[cite: 1].

## Setup & Execution (VS Code)
```powershell
# 1. Create and activate a virtual environment from the project root
python -m venv .venv
.venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run training and evaluation
python src/train_credit_model.py
```

## Outputs
- `outputs/model_metrics.csv`: Precision, Recall, F1-Score, and ROC-AUC comparison table.
- `outputs/roc_curves.png`: ROC curve comparison chart across models.
- `outputs/best_credit_model.joblib`: Serialized best-performing pipeline (selected by highest ROC-AUC).
