# Online Retail II customer repeat purchase · Phase 11: Model Saving & Deployment

Script: [`phase11_deployment.py`](../phase11_deployment.py). Generated 2026-12-07 18:19 UTC.


## Step 50 · Model Serialization

| Item | Value |
|---|---|
| File | artifacts/repeat_model.pkl |
| Size | 1 kB |
| Reloaded copy predicts identically | yes |


## Step 51 · Preprocessing Pipeline Saving

Saved with the model: the feature list, which features are log-transformed, the training medians, means and standard deviations, the country vocabulary, the cutoff and the 90-day horizon.


## Step 52 · API Integration

`artifacts/repeat_model.json` holds the test metrics, the comparison of all models and the scored customer base. The backend serves it at **GET /api/ai/retail-repeat-model** (`backend/app/services/retail_repeat.py`).

In-process API test: the service returned model `Linear Regression` with test F1 0.7201: **matches**.


## Step 53 · Frontend Integration

Admin console → Models page, card **'Will the customer buy again?'**: test scores, number of high-value customers predicted not to return and the spend they represent.


## Step 54 · Real-World Input Testing

| Input | P(came back) | Prediction | Result |
|---|---|---|---|
| Loyal regular | 0.999 | came back | ok |
| One-time buyer long ago | 0.228 | not back | ok |
| Unknown country, many blanks | 0.519 | came back | ok |
| Big returner | 0.809 | came back | ok |

Hand-written customers go through the **saved** preprocessing and model. Missing values fall back to the training medians and an unknown country to the 'other' column, so incomplete input does not break the prediction.


## Step 55 · Monitoring

| Feature | PSI test vs training |
|---|---|
| recency_days | 0.0037 |
| frequency | 0.0072 |
| monetary | 0.0202 |

- Each quarter, move the cutoff forward, rebuild the customer table (Phase 4) and compare the new customers' feature distributions with `repeat_monitoring_reference.json` (PSI > 0.25 → retrain).
- After 90 days the true outcome is known: alert if F1 falls below 0.67.
- Retrain by rerunning phases 1 to 11; the API reads the new JSON on restart.
