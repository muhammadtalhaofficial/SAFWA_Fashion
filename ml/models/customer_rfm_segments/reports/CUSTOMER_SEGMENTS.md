# Customer segments (H&M): RFM K-Means

Generated 2026-12-07 by `ml/models/customer_rfm_segments/train.py` from `ml/datasets/cleaned/hm/hm_customer_features.csv` (built by `ml/data_cleaning/hm/step4_customer_features.py`).

- 1,337,540 customers who bought before 2020-08-24. Features use only purchases before that date.
- The weeks 2020-08-24 to 2020-09-22 were held out to check the segments afterwards.
- Clustering features: recency (log days), frequency (log shopping days), monetary (log spend). recency, frequency, spend*100 as log(1 + x); then (x - mean) / std. Age and online share are used to describe the segments, not to form them (see section 4).
- Why the log and the scaling: the EDA showed recency, frequency and spend are very skewed (top 10% of customers bring 51% of spend). Without the log a few heavy buyers would form their own clusters; without scaling, the feature with the widest range would dominate distances.

## 1. Choosing the number of segments

![choosing k](../charts/01_choosing_k.svg)

| k | Silhouette (higher better) | Davies-Bouldin (lower better) | Stability ARI | Inertia |
|---|---|---|---|---|
| 2 | 0.473 | 0.793 | 0.999 | 1,737,742 |
| 3 | 0.377 | 1.015 | 0.994 | 1,290,668 |
| 4 **chosen** | 0.385 | 0.963 | 0.992 | 1,026,450 |
| 5 | 0.330 | 1.003 | 0.725 | 863,032 |
| 6 | 0.328 | 0.967 | 0.761 | 748,333 |
| 7 | 0.307 | 0.978 | 0.572 | 663,280 |
| 8 | 0.311 | 1.000 | 0.783 | 603,481 |

Rule: highest silhouette among k = 3..8 with stability ARI >= 0.9. Stability is the adjusted Rand index between K-Means runs started from different random seeds: near 1 means the same segments come back every time.

## 2. The segments

![segments](../charts/02_segments_pca.svg)

| # | Segment | Channel | Customers | Revenue share | Median days since last buy | Median shopping days | Median age | Bought in held-out weeks | Suggested action |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Active frequent high spenders, 30 to 44 | online and in store | 275,742 (20.6%) | 64.6% | 23 | 16 | 31 | 45.1% | Protect: early access and new-in alerts; no discount needed. |
| 2 | Lapsed regular buyers, 30 to 44 | mostly online | 325,384 (24.3%) | 24.2% | 165 | 6 | 32 | 15.3% | Win back: targeted offer and new-in picks; they bought regularly before. |
| 3 | Lapsed occasional buyers, 30 to 44 | mostly online | 534,917 (40.0%) | 6.6% | 420 | 1 | 33 | 3.2% | Low-cost reminders only; most will not return. |
| 4 | Cooling occasional buyers, under 30 | mostly online | 201,497 (15.1%) | 4.6% | 41 | 2 | 29 | 15.0% | Light-touch reminders of best sellers in their categories. |

Names and actions are generated from each segment's medians by fixed rules in `describe_segment()`, so they follow the data if the model is retrained.

## 3. Are the segments useful? Checked on weeks the model never saw

![held-out behaviour](../charts/03_bought_next_4_weeks.svg)

- Overall, 16.6% of these customers bought again in the held-out weeks; by segment it ranges from 3.2% to 45.1%.
- Variance in "bought again" explained by the segments (eta squared): **K-Means 0.174** vs **classic RFM scores 0.160** (quintile R+F+M score cut into the same 4 groups; group rates 2.1%, 5.6%, 14.0%, 38.1%).

## 4. Feature sets tried

| Clustering features | k chosen by the rule | Silhouette | Stability ARI | Eta squared on held-out weeks |
|---|---|---|---|---|
| R, F, M **(served)** | 4 | 0.385 | 0.992 | 0.174 |
| R, F, M + age | 3 | 0.324 | 0.999 | 0.142 |
| R, F, M + age + online share | 3 | 0.306 | 0.999 | 0.142 |

Adding age or online share made the segments less separated and less predictive of what customers did next. Online share is mostly exactly 0 or 1 for customers who shopped once, so it splits them by channel rather than by value. Both are kept as descriptions of each segment instead.

## 5. Limits

- Segmentation is descriptive, not a predictor: a dedicated churn model (next step of the plan) is what should rank individual customers. This check shows the segments separate customers who behave differently afterwards, so the actions per segment are grounded.
