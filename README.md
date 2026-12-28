# RetailGuard: Intelligent Customer Purchase Prediction and Revenue Analytics

A beginner-friendly machine learning web app that predicts whether an online shopper is likely to buy based on session browsing behavior, paired with a simple marketing revenue scenario estimator.

## Dataset
- **Source:** Kaggle — Online Shoppers Purchasing Intention Dataset
- **Size:** ~12,330 raw sessions (deduplicated before training) across 18 columns
- **Target:** `Revenue` (about 15.5% purchases vs. 84.5% non-purchases)

## Files
- `1_explore.py` — Checks data quality and saves `chart_buyers.png` and `chart_monthly.png`.
- `2_train.py` — Compares Logistic Regression and Random Forest, evaluates on a 20% test split, and saves the winning model (`retailguard_model.joblib`).
- `app.py` — Interactive Streamlit dashboard for single-shopper prediction and revenue "what-if" estimation.

## Model Results
- **Random Forest**
- **Accuracy:** 0.847
- **ROC-AUC:** 0.910
- **PR-AUC:** 0.663
- **F1-Score:** 0.620

*Note: Because non-buyers make up most sessions, ROC-AUC, PR-AUC, and F1-Score give a clearer picture than Accuracy alone. The revenue estimator uses assumed order values and uplift because the dataset does not include real currency amounts or A/B test results.*

## How to Run
```bash
python -m pip install -r requirements.txt
python 1_explore.py
python 2_train.py
python -m streamlit run app.py