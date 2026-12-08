# Exploratory data analysis: H&M

[`hm_eda.py`](hm_eda.py) explores the **clean** H&M data produced by
[`../data_cleaning/hm/step2_clean.py`](../data_cleaning/hm/step2_clean.py) and writes:

- [`reports/HM_EDA.md`](reports/HM_EDA.md): the findings, one question per section
- [`charts/`](charts/): one SVG chart per question

Each section ends with **what the finding means for the models** trained next, so
every modelling choice (lag features, log transforms, time-ordered validation,
popularity baseline, churn target) traces back to something seen in the data.

| Chart | Question |
|---|---|
| `01_weekly_units.svg` | How do sales move week by week? Trend and seasonality |
| `02_units_by_category.svg` | Which categories sell? |
| `03_customer_age.svg` | Who are the customers? |
| `04_visits_per_customer.svg` | How often do customers come back? |
| `05_days_since_last_purchase.svg` | How recently did customers buy? |
| `06_article_concentration.svg` | Do a few products sell most? |
| `07_price_distribution.svg` | How are prices spread? |
| `08_baskets_by_weekday.svg` | When do people shop? |

```bash
backend/.venv/Scripts/python.exe ml/exploratory_data_analysis/hm_eda.py
```
