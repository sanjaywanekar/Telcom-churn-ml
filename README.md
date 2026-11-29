# Telco Customer Churn Prediction

Predict which telecom customers are likely to leave, check that the probabilities can be trusted, and decide who should receive a retention offer. Includes a Streamlit dashboard with a customer scoring form, SHAP explanations and an A/B test planner.

**Live demo:** [https://telcom-churn-ml.streamlit.app/]

`Python` `pandas` `scikit-learn` `XGBoost` `LightGBM` `SHAP` `SciPy` `Streamlit` `Plotly`

---

## Results (held-out test set, 1,409 customers, real Telco data)

| Model | ROC-AUC (95% CI) | PR-AUC | Brier |
| --- | --- | --- | --- |
| Always predict the churn rate (baseline) | 0.500 | 0.265 | 0.195 |
| Contract type only (baseline) | 0.737 (0.716 - 0.758) | 0.414 | 0.163 |
| **Logistic regression (final model)** | **0.844 (0.821 - 0.865)** | **0.648** | **0.137** |
| Random forest | 0.843 (0.820 - 0.863) | 0.654 | 0.137 |
| Gradient boosting | 0.844 (0.822 - 0.866) | 0.659 | 0.136 |
| HistGradientBoosting | 0.844 (0.823 - 0.866) | 0.662 | 0.136 |
| XGBoost | 0.846 (0.824 - 0.867) | 0.665 | 0.135 |
| LightGBM | 0.848 (0.827 - 0.869) | 0.665 | 0.134 |

All six models tie within the confidence intervals, so the **one-standard-error rule** picks the simplest one, logistic regression. PR-AUC should be read against the churn rate (26.5%), not 0.5.

**Business view** (illustrative assumptions: offer cost 20, retained customer worth 300, offer saves 30% of would-be churners):

| Policy | Profit per 1,000 customers |
| --- | --- |
| Contact nobody | 0 |
| Contact everybody | 3,889 |
| Model with default threshold 0.50 | 8,126 |
| **Model with the cost-based threshold 0.20** | **11,114** |

Contacting only the riskiest 5% of customers reaches churners at 86% precision, 3.2 times better than random.

The cost numbers are assumptions, not facts about any company. The included **A/B test planner** shows how to measure the real offer success rate.

---

## What it does

```
raw CSV -> clean -> stratified 80/20 split
train part: FeatureBuilder -> ColumnTransformer -> model
            5-fold CV (2 baselines + 6 models) -> GridSearchCV
            -> one-standard-error rule -> calibration check -> cost-based threshold
test part (used once): ROC-AUC, PR-AUC, Brier + bootstrap CIs, lift, profit, confusion matrix
then: permutation importance, odds ratios, SHAP, A/B test design, dashboard
```

- **Feature engineering inside the pipeline** (`n_addons`, `auto_pay`, `avg_monthly_paid`, `charge_gap`, ...) so there is no leakage between cross-validation folds.
- **Fair model comparison:** logistic regression, random forest, gradient boosting, HistGradientBoosting, XGBoost and LightGBM, each tuned with `GridSearchCV` on the same folds and compared against two baselines.
- **Calibration:** reliability curves and Brier score; none vs sigmoid vs isotonic chosen on out-of-fold predictions. No class weights, so probabilities stay honest.
- **Decision threshold from costs,** not the default 0.50: contact a customer when `p > offer_cost / (save_rate x value)`.
- **Bootstrap confidence intervals** on every test metric.
- **Explainability:** permutation importance, logistic odds ratios and per-customer SHAP values.
- **A/B test design:** sample size, power, minimum detectable effect, and analysis of results to estimate the real save rate.

## Dashboard

```bash
streamlit run app/dashboard.py
```

| Tab | What it shows |
| --- | --- |
| Overview | Churn rate by category, distributions of churned vs stayed customers |
| Models | CV and test comparison, ROC, PR and calibration curves, top-k lift |
| Business | Sliders for offer cost, customer value, save rate and threshold; profit and confusion matrix |
| Score a customer | Form input, churn probability, risk band, SHAP explanation, what-if curve |
| Explain | Global SHAP importance, permutation importance, odds ratios |
| A/B test | Plan an experiment and analyse its results |
| Batch scoring | Upload a CSV, download scores and decisions |

## Quick start

```bash
git clone https://github.com/sanjaywanekar/Telcom-churn-ml.git
cd telcom-churn-ml
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

The repository contains a **1,000-row sample** of the data so the dashboard runs. To reproduce the full experiment, download the dataset from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), place `WA_Fn-UseC_-Telco-Customer-Churn.csv` in `data/raw/` (replacing the sample), then:

```bash
python -m src.eda            # exploratory charts and statistical tests
python -m src.train          # train, tune, evaluate (about 4 minutes)
python -m src.predict        # score example customers
streamlit run app/dashboard.py
python -m src.abtest         # plan the A/B test
pytest tests -q              # 18 automated checks
```

Use `python -m src.train --fast` for a quick smoke test.

## Project structure

```
app/dashboard.py        Streamlit dashboard
src/config.py           paths, seed, business assumptions
src/data.py             load, clean, split
src/features.py         FeatureBuilder (engineered columns)
src/pipeline.py         preprocessing, models, tuning grids
src/train.py            full experiment
src/evaluate.py         metrics, bootstrap, profit, charts
src/explain.py          SHAP / occlusion explanations
src/abtest.py           A/B sample size, power, analysis
src/eda.py              EDA and statistical tests
src/predict.py          score new customers
tests/                  pytest checks
models/                 saved pipeline (churn_model.joblib)
reports/                figures, tables, summary
```

## Honest notes

- **Modest scores are normal** on this dataset; logistic regression ties the tree models. That is a result, not a failure.
- **Random split:** the public file has no dates, so no time-based validation was possible. A deployed model would score a little lower.
- **Association, not causation.** SHAP and odds ratios explain the model, not why customers leave.
- **Cost assumptions are illustrative.** Replace them with real figures, ideally from the A/B test.
- One company's customers; results may not transfer to other markets.

## Data credit

*Telco Customer Churn* sample dataset from IBM, published on Kaggle. The repository includes only a 1,000-row random sample; 