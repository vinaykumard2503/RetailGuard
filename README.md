# RetailGuard: Intelligent Customer Purchase Prediction and Revenue Analytics

An end-to-end machine learning web application that predicts online shopper purchase intent from session browsing behavior, paired with action-tier recommendations and a scenario-based marketing revenue estimator.

- **Live App:** https://retailguard-j.streamlit.app/
- **GitHub Repository:** https://github.com/vinaykumard2503/RetailGuard

## Dataset
- **Source:** Kaggle — Online Shoppers Purchasing Intention Dataset
- **Sessions (after deduplication):** 12,205 unique visitor sessions
- **Purchase Rate:** 15.6% (binary target: `Revenue`)
- **Train / Test Split:** 80% / 20% stratified split (`2,441` test sessions: `2,059` non-purchase, `382` purchase)
- **File included:** `online_shoppers_intention.csv`

## Repository Contents
- `1_explore.py` — Exploratory checks and saved charts (`chart_buyers.png`, `chart_monthly.png`)
- `2_train.py` — Preprocessing pipeline, Logistic Regression vs. Random Forest comparison, and model export
- `app.py` — Streamlit web application (single-shopper prediction + revenue estimator)
- `retailguard_model.joblib` & `model_info.joblib` — Trained Random Forest pipeline and app metadata
- `requirements.txt` — Python dependencies
- `online_shoppers_intention.csv` — Dataset used for the project

## Model Comparison (Test Set, n = 2,441)

| Model | Accuracy | ROC-AUC | PR-AUC | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.847 | 0.910 | 0.663 | 0.620 |
| **Random Forest (Winner)** | **0.880** | **0.926** | **0.709** | **0.664** |

### Random Forest Classification Report
| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| No Purchase (0) | 0.952 | 0.904 | 0.927 | 2,059 |
| Purchase (1) | 0.593 | 0.754 | 0.664 | 382 |

### Top 5 Feature Importances (Random Forest)
1. `PageValues` — 0.419
2. `ExitRates` — 0.094
3. `ProductRelated_Duration` — 0.075
4. `ProductRelated` — 0.055
5. `BounceRates` — 0.045

*Note: With only 15.6% buyers, ROC-AUC, PR-AUC, and F1-Score are more informative than Accuracy alone. The Revenue Estimator in `app.py` models configurable "what-if" assumptions because the Kaggle CSV does not include actual order amounts or A/B test results.*

## How to Run Locally
```bash
python -m pip install -r requirements.txt
python 1_explore.py
python 2_train.py
python -m streamlit run app.py
