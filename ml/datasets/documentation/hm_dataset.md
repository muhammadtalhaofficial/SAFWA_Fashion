# H&M Personalized Fashion Recommendations

- **Source:** Kaggle competition released by H&M Group (2022)
- **URL:** https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data
- **Licence:** competition data, non-commercial research and education; no redistribution
- **Files:** in `ml/datasets/raw/H&M Personalized Fashion Recommendations/` (not in git)

| File | Rows | Size | Columns |
|---|---|---|---|
| transactions_train.csv | 31,788,324 | 3,488 MB | t_dat, customer_id, article_id, price, sales_channel_id |
| customers.csv | 1,371,980 | 207 MB | customer_id, FN, Active, club_member_status, fashion_news_frequency, age, postal_code |
| articles.csv | 105,542 | 36 MB | 25 product columns (type, group, colour, department, …) |

Purchases run from September 2018 to September 2020. Prices are scaled by H&M so the real
currency is hidden. The product images are not used.

## Preparation

- The transactions file is too large to hold in memory, so it is **streamed** in chunks
  (`ml/pipelines/churn_hm/hm_lib.py`, `iter_table`).
- Cleaning (`ml/data_cleaning/hm/`) applies 18 recorded rules: missing values, price
  outliers, and repeated same-day rows merged into a quantity column. That leaves
  28,728,083 purchase lines. Cleaned files go to `ml/datasets/cleaned/` (not in git);
  the first rows are in `ml/datasets/samples/hm_samples/`.
- Forecasts and churn labels are built from dates, so every split is by time or by
  customer, never a random split of purchase lines.

## Where it is used

| Model | Code |
|---|---|
| Churn: buys again in the next 30 days (11 phases) | `ml/pipelines/churn_hm/` |
| Demand forecast, store total | `ml/models/store_demand_forecast/` |
| Demand forecast per category | `ml/models/demand_by_category/` |
| Customer segments (RFM + K-Means) | `ml/models/customer_rfm_segments/` |
| Product recommendations | `ml/models/product_recommendations/` |
