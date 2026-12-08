# RentTheRunway Clothing Fit

- **Source:** UCSD McAuley Lab, released with Misra, Wan and McAuley, *Decomposing fit
  semantics for product size recommendation in metric spaces*, RecSys 2018
- **URL:** https://cseweb.ucsd.edu/~jmcauley/datasets.html#clothing_fit
  (Kaggle mirror: *Clothing Fit Dataset for Size Recommendation*)
- **Licence:** academic research; cite the paper
- **File:** `ml/datasets/raw/Clothing Fit Dataset for Size Recommendation/renttherunway_final_data.json/renttherunway_final_data.json`
  (JSON lines, 123 MB, not in git). The ModCloth file from the same release is not used.

## Contents

192,544 rentals, 15 columns. One row is one rental: the renter's body, the size rented,
and whether it fitted. Measurements arrive as text (`137lbs`, `5' 8"`, `34d`) and are
converted to numbers during cleaning.

| Column | Meaning | Empty |
|---|---|---|
| fit | renter's verdict: small, fit or large (**target**) | 0 |
| weight, height, age | renter's body | 29,982 / 677 / 960 |
| bust size | band and cup, e.g. 34d | 18,411 |
| body type | one of 7 types | 14,637 |
| size, category, rented for | the garment and the occasion | 0 / 0 / 10 |
| rating, review_text, review_summary | the renter's review | 82 / 2 / 16 |
| review_date, user_id, item_id | identifiers and date | 0 |

Target balance: fit 73.8%, small 13.4%, large 12.8%. Because the classes are imbalanced,
macro F1 is the headline metric, not accuracy.

## Where it is used

| Use | Code | Report |
|---|---|---|
| Size fit model (Size Finder) | `ml/pipelines/size_fit_renttherunway/` | `reports/phase01…phase11` |
| Cleaning rules | `ml/common/fit_data.py` (before/after report: `ml/data_cleaning/renttherunway/`) | Phase 3 report |
| Review sentiment (rating and review text) | `ml/models/review_sentiment/train.py` | `artifacts/` |

The review fields are left out of the fit model's inputs: a shopper can't type them in
before renting, and they would leak the answer.
