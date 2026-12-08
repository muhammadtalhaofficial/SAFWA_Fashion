# RentTheRunway clothing fit · Phase 3: Data Cleaning

Script: [`phase03_cleaning.py`](../phase03_cleaning.py). Generated 2026-12-07 15:31 UTC.


## Step 13 · Handle Missing Values

**Target missing:** 0 rows dropped (a row without the outcome cannot be used for training or testing).

| Input | Blank rows | Decision |
|---|---|---|
| weight | 29,982 | keep the row; blank number filled with the **training split's median** in Phase 5 |
| bust size | 18,411 | keep the row; blank number filled with the **training split's median** in Phase 5 |
| body type | 14,637 | keep the row; blank goes to an 'other / missing' category |
| age | 960 | keep the row; blank number filled with the **training split's median** in Phase 5 |
| height | 677 | keep the row; blank number filled with the **training split's median** in Phase 5 |
| rented for | 10 | keep the row; blank goes to an 'other / missing' category |

Inputs are **not** filled here on purpose: a fill value computed on all rows would leak information from the future test rows into training. Phase 4 defines the imputer and Phase 5 fits it on the training split only. Phase 2 showed that blank rows have the same outcome mix as the rest, so dropping them would only throw data away.


## Step 14 · Remove Duplicates

| Duplicate type | Removed |
|---|---|
| Exact copies (every column equal) | 189 |
| Same user, item and review date (one rental entered twice) | 4 |

A third kind, different rentals that are identical on every model input, only becomes visible once ids are removed; step 18 handles it.


## Step 15 · Handle Outliers

| Feature | Plausible range | Values cleared |
|---|---|---|
| weight_lbs | 70 to 400 | 6 |
| height_in | 48 to 84 | 0 |
| age | 12 to 99 | 131 |
| size | 0 to 58 | 0 |
| bust_band | 26 to 50 | 0 |

Only physically impossible values are treated as errors (age 0 to 5 or over 99, adults under 70 lb). They are cleared to blank and later imputed, so the rest of each row is kept. Values outside the IQR fence in Phase 2 are real tall, heavy or petite customers and are **kept**: removing them would make the model worst exactly for the shoppers who most need size advice. Tree models are insensitive to them and linear models see them after standard scaling (Phase 4).


## Step 16 · Fix Data Types

| Raw column | Raw example | Converted to | New column | Example |
|---|---|---|---|---|
| weight | '137lbs' | float (pounds) | weight_lbs | 137 |
| height | 5' 8" | float (inches) | height_in | 68 |
| bust size | '34d' | int band + text cup | bust_band, bust_cup | 34.0, d |
| age | '28' | float | age | 28 |
| size | 14 | float | size | 14 |


## Step 17 · Correct Inconsistent Data

Text labels are lower-cased and trimmed, then spelling variants are merged:

| Change | Rows |
|---|---|
| cup 'd+' → 'dd' | 3,950 |
| cup 'ddd/e' → 'ddd' | 2,598 |
| category 'pants' → 'pant' | 422 |
| category 'culottes' → 'culotte' | 188 |
| category 'leggings' → 'legging' | 112 |
| category 'tee' → 't-shirt' | 22 |
| category 'trousers' → 'trouser' | 18 |
| category 'kaftan' → 'caftan' | 17 |
| category 'skirts' → 'skirt' | 7 |
| category 'sweatershirt' → 'sweatshirt' | 4 |
| rented for 'party: cocktail' → 'party' | 1 |

Without this, 'pant' and 'pants' would be learned as different garments, and the cups 'd+' and 'ddd/e' (6,558 rows) had no place on the cup scale and silently became unknown.


## Step 18 · Remove Irrelevant Features

| Removed column | Reason |
|---|---|
| user_id | identifier |
| item_id | identifier |
| rating | known only after the rental (leakage) |
| review_text | known only after the rental (leakage); used by the sentiment model instead |
| review_summary | known only after the rental |
| review_date | not a property of body or garment |
| weight, height, bust size (text) | replaced by the numeric columns from step 16 |

With ids and dates gone, 13,129 rows are identical to another row on every remaining column (same measurements, size, garment, occasion and outcome). One copy of each is kept so the same example cannot appear in both the training and the test split, which would make test scores look better than they are.


## Summary of Phase 3

| After | Rows |
|---|---|
| Raw data | 192,544 |
| 13 · rows without target removed | 192,544 |
| 14 · duplicates removed | 192,351 |
| 15 · outliers cleared (no rows removed) | 192,351 |
| 16 · types fixed | 192,351 |
| 17 · labels made consistent | 192,351 |
| 18 · irrelevant columns removed, then identical rows | 179,222 |

| Clean column | Type | Blank |
|---|---|---|
| weight_lbs | float | 28,076 |
| height_in | int | 662 |
| age | float | 1,047 |
| size | float | 0 |
| bust_band | float | 17,359 |
| bust_cup | str | 17,359 |
| body_type | str | 13,901 |
| category | str | 0 |
| rented_for | str | 9 |
| fit | str | 0 |

Target after cleaning: fit 130,216 (72.7%), small 25,100 (14.0%), large 23,906 (13.3%)
