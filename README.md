# Early Hospital Readmission Prediction
### Machine Learning for Clinical Risk Stratification

## Overview
This project applies machine learning to predict early hospital readmission 
(within 30 days) in diabetic patients using the UCI Diabetes 130-US Hospitals 
dataset (1999–2008). Early readmission is a key clinical and economic indicator; identifying high-risk patients at discharge enables targeted interventions.

## Problem Statement
Given administrative clinical data from a patient's hospital encounter, predict 
whether they will be readmitted within 30 days of discharge.

This is framed as a binary classification problem:
- `1` = readmitted within 30 days (high risk)
- `0` = not readmitted early

## Dataset
- **Source:** UCI Machine Learning Repository
- **Size:** 98,053 patient encounters after cleaning
- **Features:** 92 after preprocessing
- **Class imbalance:** ~11% positive class (early readmission)

## Methodology

### Preprocessing
- Dropped zero-variance and low-signal columns
- Ordinal encoded age brackets
- Frequency encoded medical specialty
- Mapped ICD-9 diagnosis codes to 9 clinical categories
- One-hot encoded remaining categorical features
- Class imbalance addressed via class weighting and `scale_pos_weight`

### Models
Three models were trained and compared:

| Model | ROC-AUC | Early Recall | Early F1 |
|---|---|---|---|
| Random Forest (baseline) | 0.64 | 0.04 | 0.07 |
| Random Forest (tuned) | 0.66 | 0.38 | 0.27 |
| XGBoost | 0.67 | 0.54 | 0.27 |
| Logistic Regression | 0.64 | 0.50 | 0.25 |

### Hyperparameter Tuning
Random Forest was tuned using RandomizedSearchCV (20 iterations, 3-fold 
cross validation) optimising for ROC-AUC.

## Results
XGBoost achieved the best overall performance — AUC of 0.67 and early 
readmission recall of 0.54, correctly identifying more than half of 
high-risk patients.

All models plateau around AUC 0.63–0.67, suggesting a performance ceiling 
with administrative claims data. This dataset lacks richer clinical signals 
such as vital signs trends, lab time series, and clinical notes — limitations 
well documented in the readmission prediction literature.

## Key Findings
![Feature Importances](data/rf_feature_importances.png)

Prior inpatient visits (`number_inpatient`) was the strongest predictor of 
early readmission, followed by number of lab procedures and medications — 
consistent with clinical literature on readmission risk factors.

![ROC Curves](data/roc_all_models.png)

## Limitations & Future Work
- Explore SMOTE oversampling as alternative to class weighting
- Apply LSTM or Transformer models to capture temporal visit patterns
- Integrate richer multi-modal data (vitals, lab trends, clinical notes)
- Extend to MIMIC-III for a richer, more complex clinical dataset

## Tech Stack
- Python, Pandas, NumPy
- Scikit-learn, XGBoost
- Matplotlib, Seaborn

## How to Run
```bash
pip install -r requirements.txt
jupyter lab
```
Run notebooks in order:
1. `notebooks/01_eda.ipynb`
2. `notebooks/02_preprocessing.ipynb`
3. `notebooks/03_modelling.ipynb`