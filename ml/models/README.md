# Models: single-script trained models

Each folder is one trained model. `train.py` trains it, writes the saved model to `artifacts/`,
and (for most) a readable report to `reports/` and charts to `charts/`. The backend reads the
`artifacts/` file and shows the result in the store or the admin console.

| Folder | What it predicts | Algorithm | Dataset | Shown in |
|---|---|---|---|---|
| [`store_demand_forecast/`](store_demand_forecast/) | Weekly units sold, whole store | Linear Regression (trend + seasonality) | H&M | Admin · Overview and Forecast |
| [`demand_by_category/`](demand_by_category/) | Next week's units per category | Gradient Boosting vs seasonal baselines | H&M | Admin · Forecast |
| [`customer_rfm_segments/`](customer_rfm_segments/) | Customer groups by recency, frequency, spend | K-Means, k = 4 | H&M | Admin · ML Analytics |
| [`product_recommendations/`](product_recommendations/) | 12 products each customer is likely to buy | Gradient Boosting ranker | H&M | Admin · ML Analytics |
| [`review_sentiment/`](review_sentiment/) | Is a review positive, neutral or negative? | Multinomial Naive Bayes (words, two-word phrases, negation; `text_features.py`) | RentTheRunway reviews | Store reviews, Admin · ML Analytics |

Run any of them from the project root folder, for example:

```
backend/.venv/Scripts/python.exe ml/models/product_recommendations/train.py
```

The H&M models need the cleaned files first (`ml/data_cleaning/`, steps 1 to 4).

Churn (will a customer buy again?) is not here: it follows the 11 phases in
[`../pipelines/churn_hm/`](../pipelines/churn_hm/), and that one model feeds both the Models page and the
ML Analytics churn panel.
