# CodeAlpha_CreditScoringModel
# Credit Scoring Model — CodeAlpha ML Internship

## Overview
This repository implements a supervised machine learning pipeline to Predicts whether a credit applicant is likely to repay or default using billing history, repayment behavior, and credit utilization features, comparing Logistic Regression, Decision Tree, and Random Forest models.

## Features & How It Works
- **Inputs & Engineered Signals:** Credit limit capacity, 6-month bill/payment totals and averages, payment-to-bill ratio, average credit utilization, and delinquency summary features.
- **Pipeline:** `ColumnTransformer` + `Pipeline` with imputation, scaling/encoding, and stratified train/test splitting with class balancing.
- **Models Compared:** Logistic Regression, Decision Tree, and Random Forest.

## Structure
```text
CodeAlpha_CreditScoringModel/
├── data/default_of_credit_card_clients.csv
├── outputs/
│   ├── best_credit_model.joblib
│   ├── model_metrics.csv
│   └── roc_curves.png
├── src/train_credit_model.py
├── README.md
└── requirements.txt
```

## Quick Start
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src/train_credit_model.py
```

## What It Evaluates
- **Precision, Recall, F1-Score, ROC-AUC** (with class balancing and a stratified train/test split)
- Saved artifacts in `outputs/` for metric tables, ROC curves, and the top pipeline
