# H&M customer churn · Phase 5: Splitting the Dataset

Script: [`phase05_split.py`](../phase05_split.py). Generated 2026-12-07 17:31 UTC.


## Step 25 · Training Set

| Set | Customers | Share | Bought again | Median days since last purchase |
|---|---|---|---|---|
| Training | 70,000 | 70.0% | 17.07% | 141 |
| Validation | 15,000 | 15.0% | 17.07% | 141 |
| Test | 15,000 | 15.0% | 17.07% | 140 |

70,000 customers train the models. The split is **stratified**: each set keeps the same share of customers who bought again, so a lucky or unlucky set cannot distort the scores. The other columns show the sets are alike in behaviour too.


## Step 26 · Validation Set

15,000 validation customers are used in Phases 7 to 9 to pick the decision threshold, compare the eight algorithms and tune hyperparameters. With about 2,561 positives, one customer moves F1 by less than 0.0001, so validation differences are meaningful (unlike the small datasets, where cross-validation decides).


## Step 27 · Testing Set

15,000 test customers are scored **once**, in Phase 10, after every choice is final. Phase 10 also tests on a later month (cutoff 2020-08-24) that no phase has looked at.

| Check | Result |
|---|---|
| Customers in two sets | 0 |
| Every customer in exactly one set | yes |
| Duplicate customers in the sample | 0 |
