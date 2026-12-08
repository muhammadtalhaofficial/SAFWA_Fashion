# Online Retail II customer repeat purchase · Phase 10: Final Testing

Script: [`phase10_final_testing.py`](../phase10_final_testing.py). Generated 2026-12-07 18:19 UTC.


## Step 45 · Load Best Model

| Item | Value |
|---|---|
| Model | Linear Regression |
| Hyperparameters | l2=1.0 |
| Threshold | 0.48 |
| Serialized size | 1 kB |
| SHA-256 | 1f51f1f4175664ae… |


## Step 46 · Unseen Data Testing

| Metric | Test | Validation |
|---|---|---|
| Accuracy | 0.7389 | 0.7424 |
| Precision | 0.676 | — |
| Recall | 0.7703 | — |
| F1 (came back) | 0.7201 | 0.7112 |
| ROC-AUC | 0.8175 | — |
| Brier score | 0.1756 | — |

![test confusion](../charts/phase10_confusion_test.svg)

| Algorithm (test) | F1 | Accuracy | ROC-AUC |
|---|---|---|---|
| Random Forest | 0.725 | 0.7452 | 0.8242 |
| Linear Regression | 0.7201 | 0.7389 | 0.8175 |
| Logistic Regression | 0.7186 | 0.7389 | 0.8152 |
| Gradient Boosting | 0.7149 | 0.7402 | 0.825 |
| Gradient Descent | 0.7145 | 0.7326 | 0.8161 |
| SVM | 0.7114 | 0.7275 | 0.8127 |
| KNN | 0.7062 | 0.692 | 0.8137 |
| Decision Tree | 0.6927 | 0.6502 | 0.8045 |
| baseline | 0.6394 | 0.7098 | 0.6962 |


## Step 47 · Prediction Testing

| Customer | Purchases | Days since last | P(came back) | Predicted | Actual |
|---|---|---|---|---|---|
| 18098 | 1 | 306 | 0.436 | not back | not back |
| 16168 | 57 | 5 | 0.999 | came back | came back |
| 17344 | 1 | 638 | 0.046 | not back | came back |
| 15662 | 2 | 571 | 0.002 | not back | not back |
| 15149 | 4 | 44 | 0.551 | came back | not back |
| 16541 | 1 | 645 | 0.05 | not back | not back |
| 17640 | 5 | 289 | 0.478 | not back | came back |
| 14063 | 7 | 597 | 0.217 | not back | not back |
| 17064 | 2 | 93 | 0.437 | not back | came back |
| 16814 | 31 | 19 | 0.999 | came back | came back |

Behaviour check: the same customer with their last purchase further and further in the past:

| Days since last purchase | P(came back) |
|---|---|
| 7 | 0.612 |
| 30 | 0.599 |
| 90 | 0.563 |
| 180 | 0.51 |
| 365 | 0.401 |

P(came back) falls as the last purchase gets older: **passed**.


## Step 48 · Error Analysis

| Error | Customers |
|---|---|
| predicted back, did not come | 127 |
| predicted not back, came | 79 |

| Group | Test customers | Error rate |
|---|---|---|
| 1 purchase | 213 | 16.9% |
| UK | 713 | 26.4% |
| 5+ purchases | 287 | 24.4% |
| 2-4 purchases | 289 | 34.6% |
| outside UK | 76 | 23.7% |

The highest error rate is in the group **2-4 purchases** (34.6%). Customers with many purchases are easy (they keep coming) and long-gone one-time buyers are easy (they stay away); occasional buyers sit on the boundary, where a single Christmas order decides the label.


## Step 49 · Generalization Testing

| Split | F1 |
|---|---|
| Training | 0.7013 |
| Validation | 0.7112 |
| Test | 0.7201 |

Test F1 is 0.009 above validation: the model generalises to customers it never saw.
