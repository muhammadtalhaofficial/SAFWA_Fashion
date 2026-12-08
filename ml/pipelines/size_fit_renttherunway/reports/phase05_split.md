# RentTheRunway clothing fit · Phase 5: Splitting the Dataset

Script: [`phase05_split.py`](../phase05_split.py). Generated 2026-12-07 16:48 UTC.


## Step 25 · Training Set

| Rows | Share of data | small | fit | large | Used for |
|---|---|---|---|---|---|
| 125,455 | 70.0% | 14.0% | 72.7% | 13.3% | fit model parameters; also the only rows Phase 4 learned from |


## Step 26 · Validation Set

| Rows | Share of data | small | fit | large | Used for |
|---|---|---|---|---|---|
| 26,883 | 15.0% | 14.0% | 72.7% | 13.3% | compare algorithms, tune hyperparameters and decision thresholds |


## Step 27 · Testing Set

| Rows | Share of data | small | fit | large | Used for |
|---|---|---|---|---|---|
| 26,884 | 15.0% | 14.0% | 72.7% | 13.3% | untouched until Phase 10; one final, honest score |


## Checks

- Splits are disjoint: 0 rows shared.
- Every one of the 179,222 clean rows is in exactly one split: True.
- Stratified by class with a fixed seed (42), so the split is the same on every run.
- Feature matrix: 179,222 rows × 70 columns; no blanks left: True.
- Phase 3 removed rows identical on every input, so no example appears in two splits.

![split sizes](../charts/phase05_split.svg)
