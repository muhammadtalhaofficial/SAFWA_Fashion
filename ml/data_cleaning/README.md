# Data cleaning: step 2 of the workflow

Turns each raw download in `ml/datasets/raw/` into clean, model-ready files in `ml/datasets/cleaned/`,
and writes a **before-vs-after report** for every dataset. One folder per dataset:

| Folder | Files, in run order | Report |
|---|---|---|
| [`hm/`](hm/) | `step1_profile_raw.py` → `step2_clean.py` → `step3_before_after_report.py` → `step4_customer_features.py` (helper: `hm_common.py`) | [`hm/reports/HM_BEFORE_AFTER.md`](hm/reports/HM_BEFORE_AFTER.md) |
| [`online_retail/`](online_retail/) | `profile_and_clean.py` (helper: `xlsx_reader.py`, reads Excel without pandas) | [`online_retail/reports/RETAIL_BEFORE_AFTER.md`](online_retail/reports/RETAIL_BEFORE_AFTER.md) |
| [`renttherunway/`](renttherunway/) | `before_after_report.py` (the cleaning itself is in `ml/common/fit_data.py`) | [`renttherunway/reports/RTR_BEFORE_AFTER.md`](renttherunway/reports/RTR_BEFORE_AFTER.md) |

## H&M, step by step

| Step | File | What it does | Output |
|---|---|---|---|
| 1 | [`hm/step1_profile_raw.py`](hm/step1_profile_raw.py) | Profiles the **raw** files as downloaded. Changes nothing. | [`hm/reports/hm_01_raw_profile.json`](hm/reports/hm_01_raw_profile.json) |
| 2 | [`hm/step2_clean.py`](hm/step2_clean.py) | Applies every cleaning rule (C1 to C7, A1 to A5, T1 to T6), logs each one, writes clean and aggregated files. | `ml/datasets/cleaned/hm/*.csv`, [`hm/reports/hm_02_cleaning_log.json`](hm/reports/hm_02_cleaning_log.json), [`hm/reports/hm_02_clean_profile.json`](hm/reports/hm_02_clean_profile.json) |
| 3 | [`hm/step3_before_after_report.py`](hm/step3_before_after_report.py) | Puts the raw and clean profiles side by side. | [`hm/reports/HM_BEFORE_AFTER.md`](hm/reports/HM_BEFORE_AFTER.md) |
| 4 | [`hm/step4_customer_features.py`](hm/step4_customer_features.py) | One row per customer: features from purchases **before** 2020-08-24, outcome (bought again, spend) from the 4 weeks **after**. Pass another cutoff (`2020-07-25` for churn training, `2020-09-23` for scoring today) to write `hm_customer_features_<cutoff>.csv`. | `ml/datasets/cleaned/hm/hm_customer_features.csv`, [`hm/reports/hm_04_customer_features.json`](hm/reports/hm_04_customer_features.json) |
| next | [`../exploratory_data_analysis/hm_eda.py`](../exploratory_data_analysis/hm_eda.py) | Explores the clean data (step 3 of the workflow). | [`../exploratory_data_analysis/reports/HM_EDA.md`](../exploratory_data_analysis/reports/HM_EDA.md) |

```bash
backend/.venv/Scripts/python.exe ml/data_cleaning/hm/step1_profile_raw.py
backend/.venv/Scripts/python.exe ml/data_cleaning/hm/step2_clean.py
backend/.venv/Scripts/python.exe ml/data_cleaning/hm/step3_before_after_report.py
backend/.venv/Scripts/python.exe ml/data_cleaning/hm/step4_customer_features.py
```

Steps 1 and 2 each stream the 3.5 GB `transactions_train.csv` once (about 32 million rows), so they
take a while. Step 3 is quick.

## Online Retail II and RentTheRunway

| Dataset | File | What it does |
|---|---|---|
| UCI Online Retail II | [`online_retail/profile_and_clean.py`](online_retail/profile_and_clean.py) | Profiles the raw rows, applies rules R1 to R10, writes `ml/datasets/cleaned/retail/online_retail_clean.csv`. Feeds the revenue-by-country panel (`ml/analytics/sales_by_country`). |
| RentTheRunway | [`renttherunway/before_after_report.py`](renttherunway/before_after_report.py) | Measures the raw file, runs the same cleaning the size-fit model uses (`ml/common/fit_data.py`), measures again. Changes nothing. |

```bash
backend/.venv/Scripts/python.exe -I ml/data_cleaning/online_retail/profile_and_clean.py   # about 2 minutes
backend/.venv/Scripts/python.exe -I ml/data_cleaning/renttherunway/before_after_report.py
```

## Cleaning rules (H&M)

| Table | Rule | Problem in the raw data | Fix |
|---|---|---|---|
| customers | C1 | duplicate ids (checked) | keep the first |
| customers | C2 | `FN`, `Active` mostly blank | blank means "no", set to 0 |
| customers | C3 | `club_member_status` blank | `UNKNOWN` |
| customers | C4 | `fashion_news_frequency` has both `None` and `NONE`, plus blanks | one label, `NONE` |
| customers | C5 | `age` blank or implausible | outside 16 to 99 cleared; blanks filled with the median; `age_missing` flag kept so models can tell |
| customers | C6 | `postal_code` is a hashed id | dropped (no signal, privacy) |
| customers | C7 | 64-character customer ids | encoded as an integer `customer_idx`; mapping saved |
| articles | A1 | duplicate ids (checked) | keep the first |
| articles | A2 | numeric code columns repeat the name columns | dropped |
| articles | A3 | placeholder labels (`undefined`, `-1`) | `Unknown` |
| articles | A4 | missing descriptions | empty text plus a `has_description` flag |
| articles | A5 | no link to the store's categories | `store_category`, `segment`, `is_fashion` added |
| transactions | T1 | malformed rows | dropped |
| transactions | T2 | prices of zero or below | dropped |
| transactions | T3 | rows pointing at unknown articles or customers | dropped |
| transactions | T4 | extreme prices | dropped if log(price) is outside Q1 − 3·IQR to Q3 + 3·IQR **of the article's product type**. Log because prices are right-skewed; per type because a coat is not an outlier just for costing more than socks |
| transactions | T5 | one row per unit sold, so identical rows repeat | merged into one line with `quantity` |
| transactions | T6 | long ids, no week field | `customer_idx` and `week_start` added |

Missing values are filled **only where the meaning is known** (a blank newsletter flag
means "not subscribed"). Age is the one statistical fill, and the flag keeps it visible.
For models that learn from age, the fill value is re-computed on the training split in
the model's own script, so no information leaks from test data.

## Output files

Large clean files are git-ignored (about 1 GB) and rebuilt by step 2:

| File | One row per | Used by |
|---|---|---|
| `hm_transactions_clean.csv` | purchase line (day, customer, article) | recommendations, churn |
| `hm_weekly_total.csv` | week | demand forecasting (store total) |
| `hm_weekly_category.csv` | week × store category × segment | demand forecasting per category |
| `hm_customer_activity.csv` | customer | segmentation (recency, frequency, spend), churn |
| `hm_article_sales.csv` | article | best sellers, popularity baseline |
| `hm_customers_clean.csv` | customer | customer features |
| `hm_articles_clean.csv` | article | product features |
| `hm_customer_index.csv` | customer | maps `customer_idx` back to the Kaggle id |

The first 200 rows of each are committed in
[`../datasets/samples/hm_samples/`](../datasets/samples/hm_samples/) so the format can be
checked without downloading the data.
