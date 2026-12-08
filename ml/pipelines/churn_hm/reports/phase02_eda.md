# H&M customer churn · Phase 2: Exploratory Data Analysis (EDA)

Script: [`phase02_eda.py`](../phase02_eda.py). Generated 2026-12-07 17:31 UTC.


## Step 6 · Data Overview

Three tables. **transactions**: one row is one item bought by one customer on one day (31,788,324 rows). **customers**: one row per member (1,371,980). **articles**: one row per product colourway (105,542). They join on customer_id and article_id.

| t_dat | customer (first 16 chars) | article_id | price | channel |
|---|---|---|---|---|
| 2018-09-20 | 000058a12d5b43e6 | 0663713001 | 0.0508 | 2 |
| 2018-09-20 | 000aa7f0dc06cd71 | 0676827002 | 0.0424 | 2 |
| 2018-09-20 | 0021da829b898f82 | 0579941002 | 0.0198 | 1 |
| 2018-09-20 | 0045c79125b4dc95 | 0211143037 | 0.0339 | 2 |
| 2018-09-20 | 007f094708bc97c9 | 0652731008 | 0.0563 | 1 |

| age | FN | Active | club_member_status | fashion_news_frequency |
|---|---|---|---|---|
| 49 |  |  | ACTIVE | NONE |
| 25 |  |  | ACTIVE | NONE |
| 24 |  |  | ACTIVE | NONE |
| 54 |  |  | ACTIVE | NONE |
| 52 | 1.0 | 1.0 | ACTIVE | Regularly |

| article_id | prod_name | product_type_name | product_group_name | colour_group_name | index_group_name |
|---|---|---|---|---|---|
| 0108775015 | Strap top | Vest top | Garment Upper body | Black | Ladieswear |
| 0108775044 | Strap top | Vest top | Garment Upper body | White | Ladieswear |
| 0108775051 | Strap top (1) | Vest top | Garment Upper body | Off White | Ladieswear |
| 0110065001 | OP T-shirt (Idro) | Bra | Underwear | Black | Ladieswear |
| 0110065002 | OP T-shirt (Idro) | Bra | Underwear | White | Ladieswear |

| Item | Value |
|---|---|
| Date range (full data) | 2018-09-20 to 2020-09-22 (734 days) |
| Products (product_code) | 47,224 |
| Distinct customers in the sample | 579,763 |
| Hashed postal codes | 352,899 |


## Step 7 · Statistical Analysis

| Feature | Count | Mean | Median | Mode | Std | Min | Q1 | Q3 | Max | Skew |
|---|---|---|---|---|---|---|---|---|---|---|
| price (sample) | 1,271,533 | 0.0278 | 0.0254 | 0.0169 | 0.0192 | 0.0002 | 0.0158 | 0.0339 | 0.5915 | 3.133 |
| age (customers) | 1,356,119 | 36.387 | 32 | 21 | 14.314 | 16 | 24 | 49 | 99 | 0.6126 |
| rows per customer (sample) | 579,763 | 2.193 | 1 | 1 | 2.153 | 1 | 1 | 3 | 80 | 4.161 |

| Feature | Count | Distinct | Mode | Mode share | Top values |
|---|---|---|---|---|---|
| club_member_status | 1,365,918 | 3 | ACTIVE | 93.2% | ACTIVE (1,272,491), PRE-CREATE (92,960), LEFT CLUB (467) |
| fashion_news_frequency | 1,355,971 | 4 | NONE | 64.7% | NONE (877,711), Regularly (477,416), Monthly (842) |
| sales_channel_id (sample) | 1,271,533 | 2 | 2 | 70.4% | 2 (895,402), 1 (376,131) |
| product_group_name (sample) | 1,271,533 | 18 | Garment Upper body | 39.5% | Garment Upper body (502,245), Garment Lower body (281,250), Garment Full body (142,202) |
| index_group_name (articles) | 105,542 | 5 | Ladieswear | 37.7% | Ladieswear (39,737), Baby/Children (34,711), Divided (15,149) |

Prices are scaled by H&M (median 0.0254); only their *relative* size matters. Ages are right-skewed (median 32, mean 36.4) and **bimodal**: one peak at 20-21 and a second at 50-51. Rows per customer are very skewed (skew 4.2): most people buy a few times, a few buy constantly. Online is 70% of rows.


## Step 8 · Missing Values Analysis

| Column | Missing | Share |
|---|---|---|
| Active | 907,576 | 66.15% |
| FN | 895,050 | 65.24% |
| fashion_news_frequency | 16,009 | 1.17% |
| age | 15,861 | 1.16% |
| club_member_status | 6,062 | 0.44% |
| detail_desc (articles) | 416 | 0.03% |
| all 5 transaction columns (full data, 31,788,324 rows) | 0 | 0.00% |

![missing values](../charts/phase02_missing.svg)

**FN** and **Active** are blank for about two thirds of customers. They are not *unknown*: the columns only ever hold 1.0, so a blank means 'not subscribed' / 'not active' (blank in both together for 65.2% of customers). Phase 3 fills them with 0. club_member_status, fashion_news_frequency and age are missing for about 1% and get a category or the median with a flag. The transaction file has **no** blanks, invalid dates or non-numeric prices (full pass).


## Step 9 · Duplicate Detection

| Check | Result | Meaning |
|---|---|---|
| Duplicate customer ids | 0 | none: one row per customer |
| Duplicate article ids | 0 | none: one row per article |
| Identical transaction rows inside the sample | 201 | same day, customer, article, price, channel |

Identical transaction lines are **not errors** here: the file has no quantity column, so a customer who buys two of the same T-shirt appears as two identical rows. Removing them would undercount sales. Phase 3 therefore *merges* them into one line with quantity = 2 (the full pass finds about 3 million such rows). Within a 1-in-25 sample most pairs are split apart, so the sample count above is far smaller than the true number.


## Step 10 · Outlier Detection

| Rule | Fence | Rows outside (sample) | Share |
|---|---|---|---|
| price, 1.5×IQR | -0.0114 to 0.0611 | 59,580 | 4.7% |
| log price, 3×IQR, all products together | 0.0016 to 0.3365 | 1,124 | 0.09% |

| Product type | Fence (log price, 3×IQR) | Sample rows | Outside |
|---|---|---|---|
| Trousers | 0.0055 to 0.1962 | 168,814 | 369 |
| Dress | 0.0035 to 0.3280 | 129,615 | 134 |
| Sweater | 0.0021 to 0.2715 | 110,953 | 66 |
| T-shirt | 0.0011 to 0.1359 | 88,360 | 5 |
| Top | 0.0021 to 0.1678 | 63,115 | 106 |
| Blouse | 0.0025 to 0.2413 | 60,232 | 17 |

A plain 1.5×IQR fence flags 4.7% of prices, but most of those are simply expensive product types (a coat is not an outlier because it costs more than a sock). The rule used in Phase 3 is therefore **per product type**, on log price, with a wide 3×IQR fence: it catches only prices that are impossible for that kind of product (heavy markdowns, data errors). Ages run 16 to 99, all plausible, so no age is removed.


## Step 11 · Data Visualization

![weekly sales](../charts/phase02_weekly_sales.svg)

| Month (sample × 25) | Items sold (estimate) | Online share |
|---|---|---|
| 2018-10 | 1,397,025 | 70% |
| 2018-11 | 1,270,625 | 72% |
| 2018-12 | 1,148,825 | 61% |
| 2019-01 | 1,263,475 | 74% |
| 2019-02 | 1,152,400 | 67% |
| 2019-03 | 1,286,750 | 72% |
| 2019-04 | 1,476,450 | 70% |
| 2019-05 | 1,560,325 | 68% |
| 2019-06 | 1,906,200 | 70% |
| 2019-07 | 1,807,500 | 68% |
| 2019-08 | 1,253,525 | 68% |
| 2019-09 | 1,227,175 | 73% |
| 2019-10 | 1,146,775 | 69% |
| 2019-11 | 1,198,050 | 73% |
| 2019-12 | 1,118,300 | 61% |
| 2020-01 | 1,076,350 | 71% |
| 2020-02 | 1,001,875 | 68% |
| 2020-03 | 1,047,750 | 85% |
| 2020-04 | 1,340,875 | 100% |
| 2020-05 | 1,361,825 | 71% |
| 2020-06 | 1,764,500 | 67% |
| 2020-07 | 1,351,500 | 61% |
| 2020-08 | 1,237,200 | 67% |

Sales peak each year in **2018-10, 2019-06, 2020-06** (summer collections; busiest single day 2019-09-28). The online share is steady around 70% except in spring 2020, when stores closed and it reached **100% in 2020-04**. Because behaviour depends on the season, a churn label must compare customers over the **same calendar window**, which a single cutoff date does.

![online share](../charts/phase02_online_share.svg)

![age histogram](../charts/phase02_age.svg)

![product groups](../charts/phase02_product_groups.svg)

![rows per customer](../charts/phase02_rows_per_customer.svg)


## Step 12 · Correlation Analysis

![customer correlation](../charts/phase02_correlation_customers.svg)

| Column A | Column B | Pearson r |
|---|---|---|
| FN | news_regularly | 0.994 |
| FN | Active | 0.98 |
| Active | news_regularly | 0.975 |
| club_active | news_regularly | 0.159 |

| Transaction column A | Column B | Pearson r |
|---|---|---|
| price | online | 0.166 |
| price | day_number | -0.022 |
| price | weekday | -0.009 |
| online | day_number | 0.021 |
| online | weekday | -0.058 |
| day_number | weekday | -0.021 |

**FN, Active and the newsletter flag move together** (r up to 0.99): they describe one thing, how engaged the member is with H&M's communication. Phase 4 checks them again at customer level and drops one if they are redundant. Row-level transaction columns are almost unrelated to each other, so the useful signals for churn are **per-customer aggregates** (recency, frequency, spend), built in Phase 4.
