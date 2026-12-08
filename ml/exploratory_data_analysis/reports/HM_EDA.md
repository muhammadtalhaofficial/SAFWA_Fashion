# H&M exploratory data analysis (clean data)

Generated 2026-12-07 by `ml/exploratory_data_analysis/hm_eda.py` from the clean files of `ml/data_cleaning/hm/step2_clean.py`. Cleaning itself is documented in `ml/data_cleaning/hm/reports/HM_BEFORE_AFTER.md`.

Charts are in `ml/exploratory_data_analysis/charts/`.

## 1. How do sales move week by week?

![1. How do sales move week by week?](../charts/01_weekly_units.svg)

**What we see**
- 104 full weeks from 2018-09-24 to 2020-09-14; the first and last weeks are partial and are left out of modelling.
- Average 302,551 units a week (std 80,091). Peak week 2019-06-24 (562,288 units), lowest 2020-03-16 (183,522).
- Average per year: 2018 297,722, 2019 313,331, 2020 289,358.
- Correlation with the previous week: 0.39; with the same week a year earlier: 0.54.

**What it means for the models**
- Last week's sales partly predict this week's (r = 0.39), so lag features (1, 2 and 4 weeks) belong in the demand model.
- The same-week-last-year correlation (r = 0.54) points to yearly seasonality: add week-of-year (sin and cos) or a 52-week lag.
- Evaluate on later weeks only (time-ordered split, no shuffling): a shuffled split would let the model see the future.

## 2. Which categories sell?

![2. Which categories sell?](../charts/02_units_by_category.svg)

**What we see**
- Top categories: T-Shirts 15.6%, Underwear & Nightwear 11.3%, Trousers 11.2%.
- By customer segment: Women 86.7%, Men 5.6%, Sport 3.9%, Kids 3.8%.
- Categories outside the store's range (underwear, swimwear, other): 19.9% of units.

**What it means for the models**
- Sales are uneven across categories, so per-category forecasts are more useful for stock decisions than one store total.
- Small categories have noisy weekly series: forecast them with shared features (one model across categories) rather than a separate model each.

## 3. Who are the customers?

![3. Who are the customers?](../charts/03_customer_age.svg)

**What we see**
- 1,371,980 customers; median age 32, mean 36.3.
- 38.5% are in their twenties; 23.2% are 50 or older.
- The age distribution has 2 peaks (around 22 and 50).

**What it means for the models**
- Age is a useful segmentation feature, but several peaks mean a single average would describe nobody: K-Means on age plus purchase behaviour should separate these groups.
- Scale age before K-Means so it does not dominate spend and frequency.

## 4. How often do customers come back?

![4. How often do customers come back?](../charts/04_visits_per_customer.svg)

**What we see**
- 32.9% of buying customers shopped on only one day; the median customer shopped on 3 days.
- The top 10% of customers account for 51.1% of spend.
- Median days since last purchase: 151 (measured at 2020-09-22).

**What it means for the models**
- Recency, frequency and spend are very skewed: log-transform them before K-Means, otherwise a few heavy buyers decide the clusters.
- Many one-time buyers make churn prediction worthwhile, and recommendations must work for customers with little history (fall back to popular items).

## 5. How recently did customers buy?

![5. How recently did customers buy?](../charts/05_days_since_last_purchase.svg)

**What we see**
- 18.0% bought in the last 30 days; 45.6% have not bought for 6 months or more.

**What it means for the models**
- A clear split between active and lapsed customers: a good target for a churn model (will this customer buy in the next 4 weeks?).

## 6. Do a few products sell most?

![6. Do a few products sell most?](../charts/06_article_concentration.svg)

**What we see**
- 104,241 articles sold at least once.
- The top 1% of articles sell 18.6% of units, the top 10% sell 60.7%, the top 20% sell 79.1%.
- Median article: 65 units over two years.

**What it means for the models**
- A 'recommend the best sellers' baseline will be strong; any recommendation model must beat it to be worth using.
- The long tail of rarely sold articles has too little data for item-to-item learning alone; recent popularity is the fallback.

## 7. Prices, weekdays and baskets

![Price distribution](../charts/07_price_distribution.svg)

![Baskets by weekday](../charts/08_baskets_by_weekday.svg)

**What we see**
- Prices are spread over two orders of magnitude, so a log scale is needed to see the shape.
- 70.5% of units were sold online (channel 2), the rest in store.
- 9,067,948 baskets (one customer on one day); 3.39 units per basket on average; 29.7% of baskets hold a single unit.
- Busiest weekday: Sat; quietest: Sun.

**What it means for the models**
- Use log(price) as a feature; raw price would be dominated by a few expensive items.
- Multi-item baskets are what item-to-item recommendations learn from ('bought together').
- Weekly totals hide the weekday pattern, which is fine for weekly forecasting.
