# H&M customer churn · Phase 11: Model Saving & Deployment

Script: [`phase11_deployment.py`](../phase11_deployment.py). Generated 2026-12-07 22:31 UTC.


## Step 50 · Model Serialization

| Item | Value |
|---|---|
| File | artifacts/churn_model.pkl |
| Size | 2,897 kB |
| Contents | algorithm, hyperparameters, decision threshold, fitted model |
| Reloaded copy predicts identically on all test customers | yes |

Python's pickle stores the fitted model object (tree splits / weights) exactly; `joblib`, the usual choice, is blocked on this machine, and pickle is what joblib uses underneath.


## Step 51 · Preprocessing Pipeline Saving

| Saved preprocessing | Value |
|---|---|
| Raw inputs the API accepts | age, age_missing, club_active, fashion_news, active_flag, recency_days, tenure_days, visits, units, spend, avg_units_per_visit, avg_price, online_share, visits_last_8w, spend_last_8w, club_member_status, fashion_news_frequency |
| Engineered features | visits_per_month, recent_visit_share, spend_per_visit, one_timer, days_since_per_gap |
| log(1 + x) applied to | visits, units, spend, avg_units_per_visit, avg_price, visits_last_8w, spend_last_8w, visits_per_month, recent_visit_share, spend_per_visit, days_since_per_gap |
| Dropped in feature selection | fashion_news, spend_per_visit |
| Model columns (after one-hot) | 27 |
| Scaling | training mean and std per numeric feature |
| Blanks | training median (raw scale for inputs, transformed scale inside the model) |

A model is only as good as the preprocessing in front of it: a customer scored with different medians or without the log transform would get a wrong probability. Every number learned in Phase 4 is saved next to the model, and the API uses the same code (`hm_lib.prepare`).


## Step 52 · API Integration

| API test (in-process) | Value |
|---|---|
| Test customers sent through the service | 300 |
| Largest difference from the pipeline's probability | 0.00005 |
| Same decision for every customer | yes |

The service receives a customer as plain numbers (raw scale, as a client would send them), runs the saved preprocessing and the saved model, and returns P(buys again), the churn risk and the decision. Differences are only the 4-decimal rounding of the response.

| Item | Value |
|---|---|
| Endpoints | GET /api/ai/hm-churn-pipeline (summary), POST /api/ai/hm-churn-predict (one customer) |
| Live HTTP test | HTTP 200, p_buys_again 0.7118 (pipeline 0.7118) |


## Step 53 · Frontend Integration

| Calibration on the test customers | Raw model | After Platt scaling |
|---|---|---|
| Average P(buys again) | 0.380 | 0.169 |
| Share who actually bought again | 0.171 | 0.171 |
| Brier score (lower is better) | 0.1648 | 0.1089 |

The model was trained with balanced class weights (Phase 7), which helps it find returners but pushes every probability up. For the admin's risk numbers the scores are calibrated with **Platt scaling**, fitted on the validation customers (a = 0.995, b = -1.505). Ranking and the decision threshold are unchanged; only the probabilities shown as 'chance to return' are corrected.

Two places in the admin console read `artifacts/churn_model.json`, so rerunning the pipeline updates both:

- **Models** page, card **'H&M churn (11-phase pipeline)'** (`backend/app/services/models_overview.py`): algorithm, test F1 and ROC-AUC against the best baseline, the later-month check.
- **ML Analytics** page, churn panel (`src/admin/ChurnPanel.tsx`, `GET /api/ai/hm-churn-pipeline`): every method on the test customers, what drives the prediction, and today's customers by risk with a contact list.

| Customers scored today | Value |
|---|---|
| Cutoff (last day of the data, outcome not known yet) | 2020-09-23 |
| Customers scored with the saved model | 1,361,792 |
| Churn risk low (0% to 50%) | 90,488 (6.6% of customers, 32.5% of past spend) |
| Churn risk medium (50% to 80%) | 324,973 (23.9% of customers, 40.8% of past spend) |
| Churn risk high (80% to 95%) | 470,032 (34.5% of customers, 20.3% of past spend) |
| Churn risk very high (95% to 100%) | 476,299 (35.0% of customers, 6.3% of past spend) |
| Valuable (top 10% by spend and bought in the last 120 days) with risk 80%+ | 1,812 |

| Feature (shuffled on the test customers) | ROC-AUC lost |
|---|---|
| visits | 0.0258 |
| recency_days | 0.0149 |
| visits_per_month | 0.0134 |
| online_share | 0.0026 |
| one_timer | 0.002 |
| age | 0.0015 |
| visits_last_8w | 0.001 |
| days_since_per_gap | 0.0006 |

Permutation importance: the bigger the drop when a feature is shuffled, the more the model relies on it.


## Step 54 · Real-World Input Testing

| Input | P(buys again) | Churn risk | Decision | Fields filled | Result |
|---|---|---|---|---|---|
| Loyal online regular | 0.9735 | 0.0265 | bought again | 0 | ok |
| One-time buyer a year ago | 0.0787 | 0.9213 | churned | 0 | ok |
| Only recency and visits known | 0.4497 | 0.5503 | churned | 13 | ok |
| Unknown club status 'VIP' | 0.5389 | 0.4611 | churned | 12 | ok |
| Text and empty values | 0.4026 | 0.5974 | churned | 13 | ok |

Every input was handled: missing fields take the training median, numbers sent as text are converted, and an unknown category falls into the 'other' column. The loyal regular scores far above the lapsed one-time buyer, as it should.


## Step 55 · Monitoring

| Feature | PSI test vs training | PSI later month vs training |
|---|---|---|
| recency_days | 0.001 | 0.0217 |
| visits | 0.0007 | 0.0003 |
| spend | 0.0005 | 0.0002 |
| online_share | 0.0002 | 0.0002 |
| visits_last_8w | 0.0001 | 0.0074 |

- **Population Stability Index** compares each month's customers with the training customers, bin by bin (deciles of training). PSI < 0.1 stable, 0.1 to 0.25 watch, > 0.25 retrain. The reference bins are in `artifacts/churn_monitoring_reference.json`.
- **Outcome check**: 30 days after scoring, the true label is known; alert if F1 drops below 0.4659 (test F1 − 0.05).
- **Retrain**: move the cutoff forward (`ml/data_cleaning/hm/step4_customer_features.py <date>`), rerun phases 4 to 11; the API reloads the new files on restart.
