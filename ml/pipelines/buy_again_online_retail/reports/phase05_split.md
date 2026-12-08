# Online Retail II customer repeat purchase · Phase 5: Splitting the Dataset

Script: [`phase05_split.py`](../phase05_split.py). Generated 2026-12-07 18:18 UTC.


## Step 25 · Training Set

| Set | Customers | Share | Came back |
|---|---|---|---|
| Training | 3,679 | 70.0% | 43.5% |
| Validation | 788 | 15.0% | 43.5% |
| Test | 789 | 15.0% | 43.6% |

70% of customers train the models, 15% (validation) are used to compare models, tune thresholds and hyperparameters, and 15% (test) are kept locked until Phase 10.


## Step 26 · Validation Set

Validation set: used in Phases 7 to 9 for every choice (threshold, model, hyperparameters).


## Step 27 · Testing Set

Test set: scored once, in Phase 10. Each customer is in exactly one set, so no customer's history is seen in training and then 'predicted' in testing. The split is **stratified**: each set has the same share of returning customers (table above).

| Check | Result |
|---|---|
| Customers in two sets | 0 |
| Every customer in exactly one set | yes |
