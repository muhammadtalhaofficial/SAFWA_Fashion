# RentTheRunway clothing fit · Phase 1: Data Collection & Loading

Script: [`phase01_collection_loading.py`](../phase01_collection_loading.py). Generated 2026-12-07 15:31 UTC.


## Step 1 · Dataset Collection

The dataset was published by the UCSD McAuley Lab with the paper *Decomposing fit semantics for product size recommendation in metric spaces* (Misra, Wan and McAuley, RecSys 2018) and is mirrored on Kaggle as **Clothing Fit Dataset for Size Recommendation**. Each record is one rental on RentTheRunway with the renter's body measurements, the size rented and whether it fitted.

| Item | Value |
|---|---|
| Source | https://cseweb.ucsd.edu/~jmcauley/datasets.html#clothing_fit |
| Mirror | https://www.kaggle.com/datasets/rmisra/clothing-fit-dataset-for-size-recommendation |
| Licence / use | academic research; cite the paper above |
| Why this dataset | it records the outcome we want to predict (did the size fit) with the body measurements a shopper can type into the Size Advisor |


## Step 2 · Data Uploading

| Item | Value |
|---|---|
| File in project | ml/datasets/raw/Clothing Fit Dataset for Size Recommendation/renttherunway_final_data.json/renttherunway_final_data.json |
| Format | JSON lines, one rental per line |
| File size | 123.3 MB |
| SHA-256 | 015dd071b6752f44… |
| Kept out of git | yes, ml/datasets/raw/ is in .gitignore (licence and size) |


## Step 3 · Data Loading

Read 192,544 records in 1.6 s with the standard `json` module. (Pandas is blocked by Windows Application Control on this machine, so each line is parsed into a Python dict; later phases turn the columns into NumPy arrays.)


## Step 4 · Data Inspection

| Item | Value |
|---|---|
| Rows | 192,544 |
| Columns | 15 |
| Size in memory (pickled) | 117.8 MB |

| Column | Stored as | Non-empty | Empty | Distinct values | Example |
|---|---|---|---|---|---|
| fit | text | 192,544 | 0 | 3 | fit |
| weight | text | 162,562 | 29,982 | 190 | 137lbs |
| height | text | 191,867 | 677 | 24 | 5' 8" |
| bust size | text | 174,133 | 18,411 | 106 | 34d |
| body type | text | 177,907 | 14,637 | 7 | hourglass |
| age | text | 191,584 | 960 | 89 | 28 |
| size | integer | 192,544 | 0 | 56 | 14 |
| category | text | 192,544 | 0 | 68 | romper |
| rented for | text | 192,534 | 10 | 9 | vacation |
| rating | text | 192,462 | 82 | 5 | 10 |
| review_text | text | 192,542 | 2 | 191,030 | An adorable romper! Belt and zipper were |
| review_summary | text | 192,528 | 16 | 154,738 | So many compliments! |
| review_date | text | 192,544 | 0 | 2,274 | April 20, 2016 |
| user_id | text | 192,544 | 0 | 105,571 | 420272 |
| item_id | text | 192,544 | 0 | 5,850 | 2260466 |

Every measurement arrives as **text** ('137lbs', 5' 8", '34d'); Phase 3 converts them to numbers.


## Step 5 · Data Understanding

| Column | Meaning | Role | Why |
|---|---|---|---|
| fit | customer's verdict after the rental: small, fit or large | TARGET | what we predict |
| weight | customer weight, text such as '137lbs' | input | body size |
| height | customer height, text such as 5' 8" | input | body size |
| bust size | band and cup, text such as '34d' | input | body size |
| body type | self-described shape (hourglass, athletic, ...) | input | body shape |
| age | customer age | input | body changes with age |
| size | numeric size the customer rented | input | the size choice being judged |
| category | garment type (dress, gown, sheath, ...) | input | garments run differently |
| rented for | occasion (wedding, party, work, ...) | input | occasion affects how fit is judged |
| rating | 1-10 score given after the rental | excluded | only known after the rental: leakage |
| review_text | free-text review after the rental | excluded (used by the sentiment model) | only known after the rental: leakage |
| review_summary | review headline | excluded | only known after the rental |
| review_date | date of the review | excluded | not a property of body or garment |
| user_id | customer id | excluded | an id, not a feature; would let the model memorise people |
| item_id | garment id | excluded | an id; 'category' carries the garment information |

**Task:** multi-class classification. Given a shopper's body measurements and the size and garment they are considering, predict whether it will be **small, fit or large**.

| Target class | Rentals | Share |
|---|---|---|
| fit | 142,058 | 73.8% |
| small | 25,779 | 13.4% |
| large | 24,707 | 12.8% |

The classes are imbalanced (most rentals fit), which Phase 4 (step 24) and the choice of metric (macro F1, Phase 8) have to account for.
