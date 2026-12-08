# H&M customer churn · Phase 3: Data Cleaning

Script: [`phase03_cleaning.py`](../phase03_cleaning.py). Generated 2026-12-07 17:28 UTC.


## Step 13 · Handle Missing Values

Blanks are filled where the blank has a known meaning, and flagged where it does not, so no customer is lost. FN / Active only ever hold 1, so a blank is 'no' (0), not 'unknown'. Missing age gets the median, plus an `age_missing` flag so the model can tell a real 32-year-old from a filled-in one.

| Rule | Table | What it does | Rows before | Rows after | Values changed |
|---|---|---|---|---|---|
| C2 | customers | FN, Active missing -> 0 | 1,371,980 | 1,371,980 | 1,802,626 |
| C3 | customers | club_member_status missing -> UNKNOWN | 1,371,980 | 1,371,980 | 6,062 |
| C5 | customers | age outside 16..99 (0) or missing -> median 32, flag age_missing | 1,371,980 | 1,371,980 | 15,861 |
| A4 | articles | detail_desc missing -> '' with has_description flag | 105,542 | 105,542 | 416 |
| T1 | transactions | drop rows with missing field, invalid date or non-numeric price | 31,788,324 | 31,788,324 | 0 |


## Step 14 · Remove Duplicates

Ids are unique. Identical lines on the same day are the same item bought more than once (the file has no quantity column), so they are **merged** into one line with a quantity instead of being deleted.

| Rule | Table | What it does | Rows before | Rows after | Values changed |
|---|---|---|---|---|---|
| C1 | customers | drop duplicate customer_id | 1,371,980 | 1,371,980 | 0 |
| A1 | articles | drop duplicate article_id | 105,542 | 105,542 | 0 |
| T5 | transactions | merge identical same-day rows into one line with quantity | 31,695,578 | 28,728,083 | 2,967,495 |


## Step 15 · Handle Outliers

Price outliers are judged against their own product type (log price, 3×IQR), so expensive coats stay and only prices impossible for that kind of product go. No price is ≤ 0 and every age is 16 to 99.

| Rule | Table | What it does | Rows before | Rows after | Values changed |
|---|---|---|---|---|---|
| T2 | transactions | drop rows with price <= 0 | 31,788,324 | 31,788,324 | 0 |
| T4 | transactions | drop price outliers (log price outside Q1-3·IQR..Q3+3·IQR of its product type) | 31,788,324 | 31,695,578 | 0 |

| Example removed | Product type | Price | Allowed range |
|---|---|---|---|
| 0294008002 | Costumes | 0.0135 | 0.0152 to 0.0183 |
| 0616086002 | Swimwear bottom | 0.0034 | 0.0038 to 0.0817 |
| 0633347005 | Underwear set | 0.0115 | 0.0143 to 0.0390 |


## Step 16 · Fix Data Types

Dates become real dates (and a week_start for weekly totals), prices floats, and the 64-character customer hash an integer index (the mapping is saved), which cuts memory and file size by about 60%.

| Rule | Table | What it does | Rows before | Rows after | Values changed |
|---|---|---|---|---|---|
| C7 | customers | customer_id (64 chars) -> customer_idx (int), mapping saved | 1,371,980 | 1,371,980 | 0 |
| T6 | transactions | encode customer_idx, add week_start | 28,728,083 | 28,728,083 | 0 |


## Step 17 · Correct Inconsistent Data

The same meaning written two ways is unified, placeholder labels become 'Unknown', and transactions must point at a known article and customer.

| Rule | Table | What it does | Rows before | Rows after | Values changed |
|---|---|---|---|---|---|
| C4 | customers | fashion_news_frequency 'None', missing -> NONE | 1,371,980 | 1,371,980 | 16,011 |
| A3 | articles | placeholder labels (undefined, -1, blank) -> Unknown | 105,542 | 105,542 | 210 |
| T3 | transactions | drop rows pointing at an unknown article or customer | 31,788,324 | 31,788,324 | 0 |


## Step 18 · Remove Irrelevant Features

Columns with no predictive meaning or that only repeat another column are dropped; a few useful groupings (store category, segment) are added for the storefront.

| Rule | Table | What it does | Rows before | Rows after | Values changed |
|---|---|---|---|---|---|
| C6 | customers | drop postal_code column (hashed, ~350k values) | 1,371,980 | 1,371,980 | 0 |
| A2 | articles | drop 10 numeric code columns that repeat a name column | 105,542 | 105,542 | 0 |
| A5 | articles | add store_category, segment, is_fashion | 105,542 | 105,542 | 0 |


## Validation of the cleaned files

| Validation rule (re-read from the cleaned files) | Passed |
|---|---|
| customers: no blank values | yes |
| customers: one row per customer_idx | yes |
| customers: FN and active are 0/1 | yes |
| customers: one spelling for 'no newsletter' | yes |
| customers: every age between 16 and 99 | yes |
| customers: postal_code removed | yes |
| articles: one row per article_id | yes |
| articles: no blank labels (except empty descriptions) | yes |
| transactions: no blank values | yes |
| transactions: every price > 0 | yes |
| transactions: every quantity ≥ 1 | yes |
| transactions: no identical lines left on a day | yes |
| transactions: line count matches the log | yes |
| transactions: units = raw rows − price outliers | yes |

| Item | Value |
|---|---|
| Customers | 1,371,980 |
| Articles | 105,542 |
| Transaction lines | 28,728,083 |
| Units sold (sum of quantity) | 31,695,578 |
| Date range | 2018-09-20 to 2020-09-22 |
| Validation time | 107 s |

Overall: 31,788,324 raw transaction rows → 92,746 impossible prices removed (0.29%) → 2,967,495 repeated lines merged into quantities → **28,728,083 clean lines**. No customer or article was dropped.
