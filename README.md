# Loan Payback Prediction — End-to-End ML Pipeline
Predict whether a borrower will repay a loan using a reproducible, industry-grade machine learning pipeline. The system prioritizes precision (minimizing false approvals) while enforcing a minimum recall requirement for business safety.

## Table of contents
- [Project Overview](#project-overview)
- [Project Structure](#project-structure)
- [Quickstart](#quickstart)
- [Data Preprocessing](#data-preprocessing)
- [EDA](#eda)
- [Modeling and Tuning](#modeling-and-tuning)
- [Threshold Selection](#threshold-selection)
- [Explainability (SHAP)](#explainability-shap)
- [Results Summary](#results-summary)

## Project Overview
This repository implements a full workflow:
- Data cleaning, feature engineering, and reproducible preprocessing (sklearn Pipeline + ColumnTransformer).
- Stratified train/validation split to preserve class balance.
- Training and Optuna hyperparameter tuning for multiple candidate models.
- Threshold optimization to satisfy business constraints (Recall ≥ 0.85) while maximizing Precision.
- Model explainability using SHAP (TreeSHAP for tree models).

Final business objective: high precision at recall ≥ 0.85.

## Project Structure
project/
```
data/
  processed/
  raw/
  Data_Preprocessing.ipynb
eda/
  Uni+Bivariate_Analysis.ipynb
models/
  1.Logistic_Regression.ipynb
  2.Random_Forest.ipynb
  3.XGBoost.ipynb
  4.LightGBM.ipynb
README.md
requirements.txt
```

## Quickstart
1. Create a venv and install requirements:
```
python -m venv venv
source venv/bin/activate   # macOS
pip install -r requirements.txt
```
2. Place raw data in `data/raw/`.
3. Run preprocessing: `data/Data_Preprocessing.ipynb`

## Data Preprocessing
- Remove duplicates and handle missing values.
- Split training data into train_set and val_set.

## EDA
Key Analysis done in `eda/Uni+Bivariate_Analysis.ipynb`:
- `id` column is not useful for prediction
- `annual_income` is right skewed, transform it using yeo-johnson
- `debt_to_income_ratio` is also right skewed, transform it using yeo-johnson
- `credit_score` needs standard scaling
- `loan_amount` needs standard scaling (not much useful)
- `interest_rate` needs standard scaling
- `gender` is useless for linear models, keep for tree based (ohe)
- `marital_status` is useless for linear models, keep for tree based (ohe)
- `education_level` is useless for linear models, keep for tree based (ohe)
- `employment_status` is useful, no classes merging (ohe)
- `loan_purpose` is useless for linear models, keep for tree based (ohe)
- `grade_subgrade` should be split into grade and subgrade features, both are useful (ohe)
- `loan_paid_back` data type should be changed to int

## Modeling and Tuning
Candidate models:
- Logistic Regression
- Random Forest
- XGBoost
- LightGBM (final)

Tuning:
- Optuna optimizing Average Precision (PR-AUC) — preferred for imbalanced problems.
- Hyperparameters tuned include learning rate, tree depth, num_leaves, subsample, and regularization.

## Threshold Selection
After selecting the best tuned model, evaluate thresholds from 0.00 → 1.00 and choose the threshold that:
- Ensures Recall ≥ 0.85
- Maximizes Precision under the recall constraint

This produces a business-usable classifier probability threshold (e.g., 0.83 for final model).

## Explainability (SHAP)
- TreeSHAP used for tree models (LightGBM/XGBoost) to compute per-feature contributions.
- Generate summary plots and beeswarm plots to explain model behavior and support audits.
- Typical insights: high debt-to-income ratio and unemployed status increase default probability; high credit score decreases risk.

## Results Summary
| Model | PR-AUC (tuned) | Best Precision @ Recall≥0.85 | Best Threshold |
|-------|----------------|------------------------------:|---------------:|
| Logistic Regression | Good     | 0.94 | 0.81 |
| Random Forest       | Good     | 0.94 | 0.56 |
| XGBoost             | Excellent| 0.95 | 0.83 |
| LightGBM (Final)    | Best     | 0.95 | 0.83 |
