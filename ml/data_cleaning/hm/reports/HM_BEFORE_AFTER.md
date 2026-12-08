# H&M data: before and after cleaning

Generated 2026-12-07 by `ml/data_cleaning/hm/step3_before_after_report.py` from the outputs of `step1_profile_raw.py` (raw data, untouched) and `step2_clean.py` (cleaning).

Dataset: **H&M Personalized Fashion Recommendations** (Kaggle): `transactions_train.csv`, `articles.csv`, `customers.csv`.

## 1. Summary

|  | Before (raw) | After (clean) |
|---|---|---|
| Transactions | 31,788,324 rows (1 row per unit) | 28,728,083 line items (31,695,578 units) |
| Customers | 1,371,980 | 1,371,980 |
| Articles | 105,542 | 105,542 |
| Missing values (customers) | 1,840,558 | 0 |
| Missing values (articles) | 416 | 0 |
| Missing values (transactions) | 0 | 0 |
| Customer columns | 7 | 7 |
| Article columns | 25 | 16 |
| Date range | 2018-09-20 to 2020-09-22 | 2018-09-20 to 2020-09-22 |

## 2. Every cleaning rule, in order

| Table | Rule | What it does | Rows before | Rows after | Removed | Values changed |
|---|---|---|---|---|---|---|
| customers | C1 | drop duplicate customer_id | 1,371,980 | 1,371,980 | 0 | 0 |
| customers | C2 | FN, Active missing -> 0 | 1,371,980 | 1,371,980 | 0 | 1,802,626 |
| customers | C3 | club_member_status missing -> UNKNOWN | 1,371,980 | 1,371,980 | 0 | 6,062 |
| customers | C4 | fashion_news_frequency 'None', missing -> NONE | 1,371,980 | 1,371,980 | 0 | 16,011 |
| customers | C5 | age outside 16..99 (0) or missing -> median 32, flag age_missing | 1,371,980 | 1,371,980 | 0 | 15,861 |
| customers | C6 | drop postal_code column (hashed, ~350k values) | 1,371,980 | 1,371,980 | 0 | 0 |
| customers | C7 | customer_id (64 chars) -> customer_idx (int), mapping saved | 1,371,980 | 1,371,980 | 0 | 0 |
| articles | A1 | drop duplicate article_id | 105,542 | 105,542 | 0 | 0 |
| articles | A2 | drop 10 numeric code columns that repeat a name column | 105,542 | 105,542 | 0 | 0 |
| articles | A3 | placeholder labels (undefined, -1, blank) -> Unknown | 105,542 | 105,542 | 0 | 210 |
| articles | A4 | detail_desc missing -> '' with has_description flag | 105,542 | 105,542 | 0 | 416 |
| articles | A5 | add store_category, segment, is_fashion | 105,542 | 105,542 | 0 | 0 |
| transactions | T1 | drop rows with missing field, invalid date or non-numeric price | 31,788,324 | 31,788,324 | 0 | 0 |
| transactions | T2 | drop rows with price <= 0 | 31,788,324 | 31,788,324 | 0 | 0 |
| transactions | T3 | drop rows pointing at an unknown article or customer | 31,788,324 | 31,788,324 | 0 | 0 |
| transactions | T4 | drop price outliers (log price outside Q1-3·IQR..Q3+3·IQR of its product type) | 31,788,324 | 31,695,578 | 92,746 | 0 |
| transactions | T5 | merge identical same-day rows into one line with quantity | 31,695,578 | 28,728,083 | 2,967,495 | 2,967,495 |
| transactions | T6 | encode customer_idx, add week_start | 28,728,083 | 28,728,083 | 0 | 0 |

## 3. Transactions

### Before

| Check | Result |
|---|---|
| Rows | 31,788,324 |
| Missing values | 0 |
| Invalid dates | 0 |
| Non-numeric prices | 0 |
| Prices <= 0 | 0 |
| Rows with unknown article | 0 |
| Rows with unknown customer | 0 |
| Identical repeated rows | 2,974,905 |
| Estimated price outliers (3·IQR of log price, per product type) | 93,920 |
| Price min / median / max | 0.00002 / 0.02541 / 0.59153 |
| Unique customers / articles | 1,362,281 / 104,547 |
| Sales channels (1 store, 2 online) | 2: 22,379,862, 1: 9,408,462 |

> H&M writes one row per unit sold, so an identical row means the same customer bought 2+ units of the same item that day; not an error.

> Prices are scaled by H&M (not real currency), roughly 0 to 0.6.

### After

| Check | Result |
|---|---|
| Line items | 28,728,083 |
| Units sold (sum of quantity) | 31,695,578 |
| Missing values | 0 |
| Price min / median / max | 0.00032 / 0.02541 / 0.59153 |
| Unique customers / articles | 1,361,792 / 104,241 |
| Weeks (Monday start) | 106 (first and last are partial: 2018-09-17, 2020-09-21) |
| Customers who bought on only one day | 447,833 |
| Quantity per line | 1: 26,189,907, 2: 2,280,225, 3: 176,681, 4: 55,223, 5: 9,201, 6: 8,158, 7: 1,721, 8: 2,120, 9: 903, 10+: 3,944 |

## 4. Customers

| Column | Missing before | Missing after | Fix |
|---|---|---|---|
| FN | 895,050 | 0 | missing = not subscribed, set to 0 |
| Active | 907,576 | 0 | missing = not active, set to 0 |
| club_member_status | 6,062 | 0 | UNKNOWN |
| fashion_news_frequency | 16,009 | 0 | 'None', 'NONE' and missing merged into NONE |
| age | 15,861 | 0 | 0 out-of-range ages also cleared; filled with the median, age_missing flag kept |
| postal_code | 0 | dropped | hashed id, no signal |

Before: fashion_news_frequency values `NONE` 877,711, `Regularly` 477,416, `<missing>` 16,009, `Monthly` 842, `None` 2.

After: `NONE` 893,722, `Regularly` 477,416, `Monthly` 842.

Age before: mean 36.4, median 32, range 16 to 99. Age after: mean 36.3, median 32, range 16 to 99 (15,861 imputed).

## 5. Articles

| Check | Before | After |
|---|---|---|
| Columns | 25 | 16 |
| Articles without description | 416 | 416 |
| Placeholder labels (Unknown, undefined) | 4,328 | all set to Unknown |
| Store category | not present | 17 categories |
| Fashion articles (in store categories) | not present | 90,837 |

Columns dropped: `product_type_no`, `graphical_appearance_no`, `colour_group_code`, `perceived_colour_value_id`, `perceived_colour_master_id`, `department_no`, `index_code`, `index_group_no`, `section_no`, `garment_group_no`.

Articles per store category: T-Shirts 14,880, Dresses 11,818, Accessories 11,183, Sweaters 10,734, Trousers 10,244, Underwear & Nightwear 9,885, Shirts 7,384, Outerwear 5,552, Footwear 5,283, Shorts 3,648, Swimwear 3,127, Skirts 2,695, Activewear 2,652, Jeans 2,172, Sweatshirts 2,143, Other 1,693, Polos 449.

## 6. What a row looks like

Raw `transactions_train.csv` (first rows):

```
t_dat,customer_id,article_id,price,sales_channel_id
2018-09-20,000058a12d5b43e67d225668fa1f8d618c13dc232df0cad8ffe7ad4a1091e318,0663713001,0.050830508474576264,2
2018-09-20,000058a12d5b43e67d225668fa1f8d618c13dc232df0cad8ffe7ad4a1091e318,0541518023,0.03049152542372881,2
2018-09-20,00007d2de826758b65a93dd24ce629ed66842531df6699338c5570910a014cc2,0505221004,0.01523728813559322,2
```

Clean `hm_transactions_clean.csv` (first rows):

```
t_dat,week_start,customer_idx,article_id,price,sales_channel_id,quantity
2018-09-20,2018-09-17,2,0663713001,0.050830508474576264,2,1
2018-09-20,2018-09-17,2,0541518023,0.03049152542372881,2,1
2018-09-20,2018-09-17,7,0505221004,0.01523728813559322,2,1
```

## 7. Files produced

| File | Rows | Used for |
|---|---|---|
| hm_transactions_clean.csv | 28,728,083 | recommendations, churn, anything per purchase |
| hm_weekly_total.csv | 106 | demand forecasting (store total) |
| hm_weekly_category.csv | 5,454 | demand forecasting per category |
| hm_customer_activity.csv | 1,361,792 | customer segmentation (recency, frequency, spend), churn |
| hm_article_sales.csv | 104,241 | best sellers, popularity baseline |
| hm_customers_clean.csv | 1,371,980 | customer features |
| hm_articles_clean.csv | 105,542 | product features, categories |

Full files are in `ml/datasets/cleaned/hm/` (git-ignored: about 1 GB). The first 200 rows of each are in `ml/datasets/samples/hm_samples/` so the format can be checked without running the pipeline.
