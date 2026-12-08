# Online Retail II customer repeat purchase · Phase 4: Data Preprocessing

Script: [`phase04_preprocessing.py`](../phase04_preprocessing.py). Generated 2026-12-07 17:06 UTC.


## Step 19 · Categorical Encoding

`country` becomes 9 0/1 columns: the 8 most common countries among training customers plus one 'other' column for every remaining or unseen country (one-hot encoding; there is no order between countries, so a single number code would invent one).

| One-hot column |
|---|
| United Kingdom |
| Germany |
| France |
| Spain |
| Belgium |
| Netherlands |
| Portugal |
| Sweden |
| __other__ |


## Step 20 · Feature Scaling

| Feature | Median (fills blanks) | Mean | Std |
|---|---|---|---|
| recency_days | 160.494 | 204.915 | 172.926 |
| frequency | 1.386 | 1.483 | 0.77 |
| monetary | 6.637 | 6.677 | 1.428 |
| avg_basket | 5.627 | 5.606 | 0.745 |
| avg_items | 5.017 | 4.993 | 0.915 |
| n_products | 3.738 | 3.694 | 1.181 |
| tenure_days | 471.483 | 429.517 | 180.989 |
| days_between | 4.832 | 4.819 | 0.782 |
| return_rate | 0 | 0.023 | 0.084 |
| purchases_last_90 | 0 | 0.356 | 0.532 |
| bought_same_season_last_year | 1 | 0.546 | 0.498 |

Standardisation z = (x − mean) / std, with the mean and std of the **training** customers. Needed by KNN (distances), SVM and the gradient-descent models (equal step sizes); harmless for the trees.


## Step 21 · Feature Transformation

| Feature | Skew before | Skew after log(1 + x) |
|---|---|---|
| frequency | 8.51 | 1 |
| monetary | 28.52 | -0.53 |
| avg_basket | 19.33 | -0.01 |
| avg_items | 41.82 | -0.25 |
| n_products | 4.61 | -0.26 |
| days_between | 1.29 | -0.28 |
| purchases_last_90 | 6.37 | 1.45 |

![raw spend](../charts/phase04_monetary_raw.svg)

![log spend](../charts/phase04_monetary_log.svg)

Counts and amounts have a long right tail (a few wholesale customers spend 100× the median). **log(1 + x)** (sign kept for the rare negative net spend) pulls the tail in, so distance-based models (KNN, SVM) and gradient descent are not dominated by a handful of customers. Recency, tenure, return rate and the 0/1 flag are not skewed enough to need it.


## Step 22 · Feature Selection

![feature correlation](../charts/phase04_correlation.svg)

| Feature | Correlation with 'came back' | Mean if not back | Mean if back | Decision |
|---|---|---|---|---|
| recency_days | -0.431 | 270.372 | 120.049 | keep |
| frequency | 0.429 | 1.192 | 1.86 | keep |
| days_between | -0.424 | 5.237 | 4.443 | keep |
| purchases_last_90 | 0.41 | 0.164 | 0.604 | keep |
| monetary | 0.39 | 6.188 | 7.31 | keep |
| n_products | 0.366 | 3.314 | 4.186 | keep |
| bought_same_season_last_year | 0.251 | 0.437 | 0.689 | keep |
| avg_basket | 0.161 | 5.501 | 5.742 | keep |
| avg_items | 0.158 | 4.866 | 5.158 | keep |
| tenure_days | 0.039 | 423.266 | 437.622 | keep |
| return_rate | -0.03 | 0.026 | 0.02 | keep |

Rule: drop a feature if it is almost unrelated to the label (|r| < 0.02), or if it is more than 0.9 correlated with another feature that is more related to the label (it repeats the same information). Nothing met the rule, so all features stay. Recency and frequency carry the most signal, as the retention literature expects.


## Step 23 · Feature Engineering

| Item | Value |
|---|---|
| Cutoff date | 2011-09-11 |
| Label window | 2011-09-11 to 2011-12-09 (90 days) |
| History used for features | 2009-12-01 to the day before the cutoff |
| Customers with history before the cutoff | 5,256 |
| Of whom bought again in the window | 2,289 (43.6%) |

The invoice lines are turned into **one row per customer**. The features are the classic **RFM** (recency, frequency, monetary) measures of customer analytics plus a few more:

| Feature | Definition |
|---|---|
| recency_days | days from the customer's last purchase to the cutoff |
| frequency | number of separate purchases (invoices, returns excluded) |
| monetary | net spend in £ (purchases minus returns) |
| avg_basket | average £ per purchase |
| avg_items | average units per purchase |
| n_products | number of different products bought |
| tenure_days | days from the first purchase to the cutoff |
| days_between | average days between purchases (tenure / (frequency − 1)) |
| return_rate | share of spend that was returned |
| purchases_last_90 | purchases in the 90 days before the cutoff |
| bought_same_season_last_year | 1 if they bought in the same 90-day window one year earlier |
| country | customer's country (categorical) |

`days_between` is undefined for one-time buyers (they have no gap between purchases); it is left blank and filled with the training median in step 20, and `frequency` = 1 tells the model these customers are one-timers. Guest lines (no customer id) cannot be attached to anyone and are not used.

| customer | recency | freq | £ net | £/basket | products | tenure | return rate | country | came back |
|---|---|---|---|---|---|---|---|---|---|
| 12346 | 235.583 | 3 | 169.36 | 25,784 | 25 | 557.453 | 0.998 | United Kingdom | 0 |
| 12347 | 39.633 | 6 | 3,402 | 567.06 | 107 | 314.403 | 0 | Iceland | 1 |
| 12348 | 158.551 | 4 | 1,388 | 347.1 | 24 | 348.376 | 0 | Finland | 1 |
| 12349 | 317.651 | 2 | 2,197 | 1,111 | 89 | 499.444 | 0.011 | Italy | 1 |
| 12350 | 220.333 | 1 | 294.4 | 294.4 | 16 | 220.333 | 0 | Norway | 0 |
| 12351 | 285.359 | 1 | 300.93 | 300.93 | 21 | 285.359 | 0 | Unknown | 0 |

The customers are split now (same seed as Phase 5: 3,679 train / 788 validation / 789 test) so that every later step learns only from the **training** customers.


## Step 24 · Class Imbalance Handling

| Class | Training customers | Share | Class weight |
|---|---|---|---|
| did not come back (0) | 2,077 | 56.5% | 0.886 |
| came back (1) | 1,602 | 43.5% | 1.148 |

The classes are moderately imbalanced. Rather than throwing customers away (undersampling) or inventing copies (oversampling), each training customer gets a **class weight** n / (2 × class count), so both classes count equally in the loss. The decision threshold is also tuned on validation in Phase 7.
