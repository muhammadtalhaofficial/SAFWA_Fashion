# H&M customer churn · Phase 4: Data Preprocessing

Script: [`phase04_preprocessing.py`](../phase04_preprocessing.py). Generated 2026-12-07 17:29 UTC.


## Step 19 · Categorical Encoding

| Categorical column | One-hot columns |
|---|---|
| club_member_status | ACTIVE, PRE-CREATE, UNKNOWN, LEFT CLUB, __other__ |
| fashion_news_frequency | NONE, Regularly, Monthly, __other__ |

`club_member_status` (ACTIVE, PRE-CREATE, LEFT CLUB, UNKNOWN) and `fashion_news_frequency` (NONE, Regularly, Monthly) have no order, so each value becomes its own 0/1 column; an extra 'other' column catches values never seen in training. The 0/1 profile flags are already one-hot encodings of yes/no.

| Item | Value |
|---|---|
| Model inputs | 27 |
| Rows | 100,000 |


## Step 20 · Feature Scaling

| Feature | Median (fills blanks) | Mean | Std |
|---|---|---|---|
| age | 32 | 36.292 | 14.167 |
| age_missing | 0 | 0.0116 | 0.107 |
| club_active | 1 | 0.9274 | 0.2595 |
| active_flag | 0 | 0.3363 | 0.4724 |
| recency_days | 141 | 215.225 | 204.124 |
| tenure_days | 535 | 466.309 | 197.937 |
| visits | 1.386 | 1.558 | 0.862 |
| units | 2.303 | 2.427 | 1.171 |
| spend | 0.2155 | 0.3712 | 0.4097 |
| avg_units_per_visit | 1.35 | 1.384 | 0.478 |
| avg_price | 0.0256 | 0.0281 | 0.0133 |
| online_share | 0.9167 | 0.6625 | 0.406 |
| visits_last_8w | 0 | 0.3165 | 0.5065 |
| spend_last_8w | 0 | 0.0459 | 0.1034 |
| visits_per_month | 0.2336 | 0.3096 | 0.2595 |
| recent_visit_share | 0 | 0.0808 | 0.1634 |
| one_timer | 0 | 0.3318 | 0.4709 |
| days_since_per_gap | 0.7405 | 0.9724 | 0.9068 |

z = (x − mean) / std with the **training** mean and std; validation, test and the later cutoff use the same numbers. Needed by KNN, SVM and the gradient-descent models; harmless for trees.


## Step 21 · Feature Transformation

| Feature | Skew (training) | Skew after log(1 + x) | Decision |
|---|---|---|---|
| age | 0.63 | 0.19 | keep |
| recency_days | 0.79 | -0.69 | keep |
| tenure_days | -0.83 | -2.38 | keep |
| visits | 4.56 | 0.77 | log(1 + x) |
| units | 5.34 | 0.37 | log(1 + x) |
| spend | 6.57 | 1.95 | log(1 + x) |
| avg_units_per_visit | 3.91 | 0.74 | log(1 + x) |
| avg_price | 3.7 | 3.34 | log(1 + x) |
| online_share | -0.7 | -0.82 | keep |
| visits_last_8w | 4.44 | 1.48 | log(1 + x) |
| spend_last_8w | 6.63 | 3.85 | log(1 + x) |
| visits_per_month | 3.57 | 1.48 | log(1 + x) |
| recent_visit_share | 2.92 | 2.51 | log(1 + x) |
| spend_per_visit | 3.73 | 2.63 | log(1 + x) |
| days_since_per_gap | 9.84 | 1.93 | log(1 + x) |

![raw spend](../charts/phase04_spend_raw.svg)

![log spend](../charts/phase04_spend_log.svg)

Rule: a continuous feature with |skew| > 2 is log-transformed when that makes it more symmetric. Transformed: **visits, units, spend, avg_units_per_visit, avg_price, visits_last_8w, spend_last_8w, visits_per_month, recent_visit_share, spend_per_visit, days_since_per_gap**. Counts and amounts have long right tails (a few customers buy hundreds of times); without the log they would dominate the distances of KNN and the gradients of the linear models.


## Step 22 · Feature Selection

![feature correlation](../charts/phase04_correlation.svg)

| Feature | Correlation with 'bought again' | Mean if churned | Mean if bought | Decision |
|---|---|---|---|---|
| visits | 0.44 | 1.386 | 2.394 | keep |
| visits_per_month | 0.409 | 0.261 | 0.543 | keep |
| units | 0.385 | 2.223 | 3.421 | keep |
| visits_last_8w | 0.385 | 0.228 | 0.746 | keep |
| spend | 0.378 | 0.301 | 0.712 | keep |
| recency_days | -0.308 | 243.73 | 76.766 | keep |
| spend_last_8w | 0.307 | 0.031 | 0.116 | keep |
| one_timer | -0.262 | 0.388 | 0.06 | keep |
| days_since_per_gap | -0.195 | 1.207 | 0.709 | keep |
| tenure_days | 0.148 | 453 | 530.953 | keep |
| recent_visit_share | 0.11 | 0.073 | 0.12 | keep |
| club_active | 0.107 | 0.915 | 0.988 | keep |
| active_flag | 0.099 | 0.315 | 0.44 | keep |
| fashion_news | 0.096 | 0.326 | 0.447 | drop (r = 0.98 with active_flag) |
| online_share | -0.057 | 0.673 | 0.611 | keep |
| avg_price | -0.051 | 0.028 | 0.027 | keep |
| age | -0.042 | 36.561 | 34.982 | keep |
| avg_units_per_visit | 0.037 | 1.376 | 1.423 | keep |
| age_missing | -0.032 | 0.013 | 0.004 | keep |
| spend_per_visit | 0 | 0.09 | 0.09 | drop (/r/ with label = 0.000) |

Rule: drop a feature that is more than 0.9 correlated with a feature more related to the label (it repeats the same information), or that is almost unrelated to the label (|r| < 0.02). Dropped: **fashion_news, spend_per_visit**. Recent activity and recency carry most of the signal, as expected for churn.


## Step 23 · Feature Engineering

| Item | Value |
|---|---|
| Cutoff | 2020-07-25 |
| Label window | 2020-07-25 to 2020-08-23 (30 days) |
| History used | 2018-09-20 to the day before the cutoff |
| Customers with history (full table) | 1,316,038 |
| Bought again, full table | 17.07% |
| Stratified sample | 100,000 |
| Bought again, sample | 17.07% |

The cleaned transactions are turned into **one row per customer** (by `ml/data_cleaning/hm/step4_customer_features.py`, a full pass over the 28.7 million lines). The label is **churn**: a customer who does *not* buy in the 30 days after the cutoff. The model predicts P(buys again); 1 − P is the churn risk. Features use only purchases before the cutoff, so the answer cannot leak into the inputs; the three *_next_4w columns are outcomes and are never used as features.

| Feature (from the customer table) | Meaning |
|---|---|
| recency_days | days since the last purchase |
| tenure_days | days since the first purchase |
| visits | days with a purchase |
| units / spend | items and money spent |
| avg_units_per_visit / avg_price | basket size, price level |
| online_share | share of items bought online |
| visits_last_8w / spend_last_8w | activity in the 8 weeks before the cutoff |
| age, age_missing, club_active, fashion_news, active_flag | profile |

Five features are **engineered** on top, because churn is about a customer's own rhythm:

| New feature | Definition |
|---|---|
| visits_per_month | visits / months of tenure (how often they shop) |
| recent_visit_share | visits_last_8w / visits (is activity rising or fading) |
| spend_per_visit | spend / visits |
| one_timer | 1 if the customer bought on a single day only |
| days_since_per_gap | recency_days / average gap between visits (late compared with their own rhythm?) |

`days_since_per_gap` is undefined for one-time buyers (no gap between purchases); it is left blank, filled with the training median in step 20, and `one_timer` = 1 tells the model why.

Split now (same seed as Phase 5): 70,000 / 15,000 / 15,000 customers. Later steps learn only from the training customers.


## Step 24 · Class Imbalance Handling

| Class | Training customers | Share | Class weight |
|---|---|---|---|
| churned: no purchase (0) | 58,049 | 82.9% | 0.603 |
| bought again (1) | 11,951 | 17.1% | 2.929 |

Only 17% buy again, so a model that always says 'churned' is 83% accurate and useless. Each training customer gets a **class weight** n / (2 × class count) so both classes count equally in the loss, and the decision threshold is tuned on validation in Phase 7. No customer is thrown away (undersampling) or copied (oversampling).
