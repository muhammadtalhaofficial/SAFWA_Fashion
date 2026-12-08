# H&M customer churn · Phase 10: Final Testing

Script: [`phase10_final_testing.py`](../phase10_final_testing.py). Generated 2026-12-07 18:02 UTC.


## Step 45 · Load Best Model

| Item | Value |
|---|---|
| Model | Random Forest |
| Hyperparameters | n_estimators=100, max_depth=10, min_leaf=50, max_features=9 |
| Decision threshold | 0.65 |
| Serialized size | 2,897 kB |
| SHA-256 | 515a17e16c7a75a9… |
| Reloaded model predicts identically | yes |


## Step 46 · Unseen Data Testing

| Metric (test, used once) | Value |
|---|---|
| Customers | 15,000 |
| Accuracy | 0.8128 |
| Precision | 0.4619 |
| Recall | 0.5841 |
| F1 (bought again) | 0.5159 |
| ROC-AUC | 0.8281 |
| Average precision | 0.5161 |

![test confusion](../charts/phase10_confusion_test.svg)

For comparison only (the choice was already made on validation), every model and baseline on the same test customers:

| Algorithm (test) | F1 | ROC-AUC | Precision | Recall | Accuracy |
|---|---|---|---|---|---|
| Linear Regression | 0.519 | 0.8299 | 0.4476 | 0.6173 | 0.8046 |
| Gradient Boosting | 0.5184 | 0.8307 | 0.4574 | 0.5982 | 0.8103 |
| Random Forest ← selected | 0.5159 | 0.8281 | 0.4619 | 0.5841 | 0.8128 |
| Decision Tree | 0.5132 | 0.8227 | 0.4231 | 0.6521 | 0.7888 |
| Logistic Regression | 0.5126 | 0.8265 | 0.4696 | 0.5642 | 0.8168 |
| Gradient Descent | 0.5124 | 0.8302 | 0.4602 | 0.5779 | 0.8122 |
| SVM | 0.5118 | 0.827 | 0.4664 | 0.567 | 0.8153 |
| RFM score (baseline) | 0.4992 | 0.8111 | 0.3851 | 0.7095 | 0.757 |
| KNN | 0.4787 | 0.8015 | 0.4211 | 0.5545 | 0.7938 |
| Rule: bought in the last 8 weeks (baseline) | 0.4573 | 0.704 | 0.3494 | 0.6615 | 0.7319 |


## Step 47 · Prediction Testing

| Customer | Days since last | Visits (log) | Online share | P(bought again) | Churn risk | Predicted | Actual |
|---|---|---|---|---|---|---|---|
| #936366 | 28 | 2.56 | 0.32 | 0.712 | 0.288 | bought again | churned |
| #167318 | 39 | 2.4 | 0.95 | 0.712 | 0.288 | bought again | bought again |
| #879940 | 208 | 2.08 | 0.08 | 0.53 | 0.47 | churned | churned |
| #479077 | 31 | 3.04 | 0.72 | 0.822 | 0.178 | bought again | churned |
| #1103775 | 313 | 1.39 | 1 | 0.213 | 0.787 | churned | churned |
| #1011755 | 79 | 1.79 | 0.75 | 0.493 | 0.507 | churned | churned |
| #1345348 | 5 | 1.95 | 0.33 | 0.602 | 0.398 | churned | bought again |
| #679894 | 380 | 1.61 | 0 | 0.331 | 0.669 | churned | churned |
| #684848 | 53 | 0.69 | 0 | 0.27 | 0.73 | churned | churned |
| #1201315 | 376 | 0.69 | 1 | 0.071 | 0.929 | churned | churned |

Behaviour check: a typical customer (median of every input), with the last purchase further and further in the past:

| Days since last purchase | P(bought again) |
|---|---|
| 3 | 0.437 |
| 14 | 0.426 |
| 30 | 0.414 |
| 60 | 0.402 |
| 120 | 0.338 |
| 365 | 0.282 |

P(bought again) falls as the absence grows: **passed**.


## Step 48 · Error Analysis

| Error type | Customers | Cost for the business |
|---|---|---|
| Predicted to buy again, churned (false positive) | 1,743 | no retention offer for someone who needed one |
| Predicted to churn, bought again (false negative) | 1,065 | a voucher spent on someone who would have come anyway |

| Group (test) | Customers | Bought again | Error rate | F1 |
|---|---|---|---|---|
| 6+ visits | 5,009 | 37.0% | 41.4% | 0.581 |
| mostly in store | 4,740 | 19.0% | 22.0% | 0.505 |
| last purchase < 30 days | 2,979 | 39.4% | 39.7% | 0.622 |
| mostly online | 10,260 | 16.2% | 17.2% | 0.522 |
| 30-180 days | 5,423 | 19.4% | 23.8% | 0.448 |
| 180+ days | 6,598 | 5.0% | 5.1% | 0.012 |
| 2-5 visits | 5,095 | 10.8% | 11.3% | 0.16 |
| one-time buyer | 4,896 | 3.1% | 3.1% | 0 |

Errors are highest for **6+ visits** (41.4% wrong; 37.0% of them bought again) and lowest for **one-time buyer** (3.1% wrong; 3.1% bought again). The hardest groups are the ones where buying again and not buying are closest to 50/50: the model cannot know whether a customer's next purchase falls inside exactly these 30 days or just after. Groups where almost everyone behaves the same way (long-gone customers stay away) are easy.


## Step 49 · Generalization Testing

| Data | Customers | Bought again | F1 | ROC-AUC | Average precision |
|---|---|---|---|---|---|
| Training (cutoff 2020-07-25) | 70,000 | 17.1% | 0.5389 |  |  |
| Validation (same cutoff) | 15,000 | 17.1% | 0.5233 | 0.8258 |  |
| Test (same cutoff) | 15,000 | 17.1% | 0.5159 | 0.8281 | 0.5161 |
| Later month: cutoff 2020-08-24, random 30,000 customers | 30,000 | 16.0% | 0.4961 | 0.8198 | 0.4882 |

![generalisation](../charts/phase10_generalisation.svg)

The test score is 0.007 below validation, so the choices made on validation did not flatter the model. The **later month** is the real deployment situation: the model, trained as of 2020-07-25, scores customers one month later, with their own new history, and still reaches ROC-AUC 0.820. The model generalises across customers and across time.
