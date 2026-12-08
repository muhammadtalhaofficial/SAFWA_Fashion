# H&M customer churn · Phase 1: Data Collection & Loading

Script: [`phase01_collection_loading.py`](../phase01_collection_loading.py). Generated 2026-12-07 17:24 UTC.


## Step 1 · Dataset Collection

**H&M Personalized Fashion Recommendations** is the data of a 2022 Kaggle competition released by H&M Group: two years of real purchase history (September 2018 to September 2020) of 1.37 million customers, with customer and product details. It is the largest and most realistic fashion e-commerce dataset available, which is why SAFWA's customer models are built on it.

| Item | Value |
|---|---|
| Source | https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data |
| Licence | competition data, for non-commercial research and education (Kaggle competition rules) |
| Files | transactions_train.csv, customers.csv, articles.csv (+ images, not used) |


## Step 2 · Data Uploading

| File | Path | Size | SHA-256 |
|---|---|---|---|
| transactions_train.csv | ml/datasets/raw/H&M Personalized Fashion Recommendations/transactions_train.csv/transactions_train.csv | 3,488 MB | 5fcc90e80355e35a… (zip) |
| customers.csv | ml/datasets/raw/H&M Personalized Fashion Recommendations/customers.csv/customers.csv | 207 MB | 52b11c76e72dfe31… (zip) |
| articles.csv | ml/datasets/raw/H&M Personalized Fashion Recommendations/articles.csv/articles.csv | 36 MB | 1c62791bac6a3db3… (zip) |

The files are kept out of git (ml/datasets/raw/ is in .gitignore): 3.5 GB unzipped, and the licence does not allow redistribution.


## Step 3 · Data Loading

Customers (1,371,980 rows) and articles (105,542) were read in full in 22 s. The transactions file is too large to hold in memory with plain Python, so it was **streamed** line by line (31,788,324 rows in 145 s) and every 25th row kept as a systematic sample (1,271,533 rows) for exploration. Full-data counts that need every row (duplicates, outliers) come from the full passes of `ml/data_cleaning/hm/step1_profile_raw.py` and `step2_clean.py`, which Phase 3 runs.


## Step 4 · Data Inspection

| File | Rows | Columns | Column names |
|---|---|---|---|
| transactions_train.csv | 31,788,324 | 5 | t_dat, customer_id, article_id, price, sales_channel_id |
| customers.csv | 1,371,980 | 7 | customer_id, FN, Active, club_member_status, fashion_news_frequency, age, postal_code |
| articles.csv | 105,542 | 25 | article_id, product_code, prod_name, product_type_no, product_type_name, product_group_name, graphical_appearance_no, graphical_appearance_name, … (25 in all) |

| Transactions column | Looks like | Example |
|---|---|---|
| t_dat | text | 2018-09-20 |
| customer_id | text | 000058a12d5b43e6 |
| article_id | text | 0663713001 |
| price | text | 0.050830508474576264 |
| sales_channel_id | text | 2 |

| Customers column | Looks like | Example | Distinct values |
|---|---|---|---|
| FN | text |  | 2 |
| Active | text |  | 2 |
| club_member_status | text | ACTIVE | 4 |
| fashion_news_frequency | text | NONE | 5 |
| age | text | 49 | 85 |
| postal_code | text (hash) | … | 352,899 |

Customer ids: 0 duplicates among the first 20 characters. Everything is text in the CSV; dates are ISO strings and prices are small decimals (H&M scaled them so the real currency is hidden).


## Step 5 · Data Understanding

| File | Column | Meaning | Use |
|---|---|---|---|
| transactions | t_dat | purchase date | time: recency, tenure, the label window |
| transactions | customer_id | who bought (64-character hash) | key to customers |
| transactions | article_id | what was bought | key to articles |
| transactions | price | price paid, scaled by H&M (not in a currency) | spend features |
| transactions | sales_channel_id | 1 = store, 2 = online | online share |
| customers | age | customer age | input |
| customers | FN / Active | subscribed to Fashion News / active flag | input |
| customers | club_member_status | ACTIVE, PRE-CREATE, LEFT CLUB | input |
| customers | fashion_news_frequency | NONE, Regularly, Monthly | input |
| customers | postal_code | hashed postal code | dropped: ~350k values, no meaning |
| articles | product / colour / section names | 25 descriptive columns | category and segment of purchases |

**Task.** Churn prediction. At a cutoff date, describe each customer only by their purchases *before* it, and predict whether they **buy again in the next 30 days**. Customers predicted not to come back are the ones a retention campaign (a voucher, an e-mail) should target. Binary classification; the label is built in Phase 4 from the dates.

| Sales channel (sample) | Rows |
|---|---|
| 1 (store) | 376,131 |
| 2 (online) | 895,402 |
