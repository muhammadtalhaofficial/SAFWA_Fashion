# Dataset Registry

SAFWA trains on three public datasets. The raw files live in `ml/datasets/raw/` and are
**not in git** (size and licence terms). Each pipeline's Phase 1 report records the exact
file, size and SHA-256 hash used.

| Dataset | Rows | Models trained on it |
|---|---|---|
| H&M Personalized Fashion Recommendations | 31.8M purchases, 1.37M customers, 105k articles | churn, demand (store total and per category), customer segments, recommendations |
| RentTheRunway clothing fit | 192,544 rentals | size fit, review sentiment |
| UCI Online Retail II | 1,067,371 invoice lines, about 5,900 customers | buy again; sales and geography panels |

## 1. H&M Personalized Fashion Recommendations

- Source: Kaggle competition by H&M Group (2022)
- URL: https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data
- Licence: competition data, non-commercial research and education; no redistribution
- Files used: `transactions_train.csv` (3.5 GB), `customers.csv`, `articles.csv` (images not used)
- Period: September 2018 to September 2020
- Cleaning: `ml/data_cleaning/hm/` (18 recorded rules; 28,728,083 purchase lines after cleaning)
- Pipeline: `ml/pipelines/churn_hm/` (11 phases); other models in `ml/models/`
- Details: [ml/datasets/documentation/hm_dataset.md](../ml/datasets/documentation/hm_dataset.md)

## 2. RentTheRunway clothing fit

- Source: UCSD McAuley Lab, from Misra, Wan and McAuley, *Decomposing fit semantics for
  product size recommendation in metric spaces*, RecSys 2018
- URL: https://cseweb.ucsd.edu/~jmcauley/datasets.html#clothing_fit
  (Kaggle mirror: *Clothing Fit Dataset for Size Recommendation*)
- Licence: academic research; cite the paper
- File used: `renttherunway_final_data.json` (JSON lines). The ModCloth file from the same
  release is not used.
- Pipeline: `ml/pipelines/size_fit_renttherunway/` (11 phases); the review text trains
  `ml/models/review_sentiment/`
- Details: [ml/datasets/documentation/clothing_fit_dataset.md](../ml/datasets/documentation/clothing_fit_dataset.md)

## 3. UCI Online Retail II

- Source: UCI Machine Learning Repository (Chen, 2019), https://doi.org/10.24432/C5CG6D
- URL: https://archive.ics.uci.edu/dataset/502/online+retail+ii
- Licence: CC BY 4.0
- File used: `online_retail_II.xlsx` (two sheets, December 2009 to December 2011)
- Pipeline: `ml/pipelines/buy_again_online_retail/` (11 phases); also `ml/analytics/`
- Details: [ml/datasets/documentation/online_retail_ii_dataset.md](../ml/datasets/documentation/online_retail_ii_dataset.md)

## 4. Outfitters product feed (store UI only)

The public Outfitters product feed fills the store with product names, prices, colours and
photos (`scripts/import_outfitters.py`). It is **not** used to train any model.

## Rules

- Targets are derived from the data and documented; no labels are invented.
- Every pipeline records rows before and after each cleaning rule.
- Check each dataset's licence before any redistribution or commercial use.
