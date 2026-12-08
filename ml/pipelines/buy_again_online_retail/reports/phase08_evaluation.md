# Online Retail II customer repeat purchase · Phase 8: Model Evaluation

Script: [`phase08_evaluation.py`](../phase08_evaluation.py). Generated 2026-12-07 18:18 UTC.


## Step 37 · Performance Evaluation

Every model scored on the validation customers with its tuned threshold.


## Step 38 · Classification Metrics

| Algorithm | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Linear Regression | 0.7424 | 0.6944 | 0.7289 | 0.7112 | 0.8029 |
| Gradient Descent | 0.736 | 0.6819 | 0.7376 | 0.7087 | 0.8021 |
| KNN | 0.7081 | 0.6281 | 0.8076 | 0.7066 | 0.8021 |
| Random Forest | 0.7386 | 0.6908 | 0.723 | 0.7066 | 0.8017 |
| Logistic Regression | 0.7386 | 0.693 | 0.7172 | 0.7049 | 0.8015 |
| SVM | 0.7297 | 0.6776 | 0.723 | 0.6996 | 0.7999 |
| Gradient Boosting | 0.736 | 0.6945 | 0.7026 | 0.6986 | 0.8021 |
| Decision Tree | 0.6586 | 0.5731 | 0.8455 | 0.6832 | 0.7837 |
| Always 'not back' (majority) (baseline) | 0.5647 | 0 | 0 | 0 | 0.5 |
| Rule: bought in the last 90 days → back (baseline) | 0.6967 | 0.697 | 0.5364 | 0.6063 | 0.6783 |

![confusion matrix](../charts/phase08_confusion.svg)

![ROC curves](../charts/phase08_roc.svg)

Precision: of customers predicted to come back, the share who did. Recall: of customers who came back, the share found. ROC-AUC: probability that a random returning customer gets a higher score than a random non-returning one (0.5 = guessing).


## Step 39 · Regression Metrics

| Algorithm | MAE | MSE (Brier) | RMSE | R² |
|---|---|---|---|---|
| Random Forest | 0.3591 | 0.1769 | 0.4206 | 0.2803 |
| Gradient Descent | 0.3563 | 0.1776 | 0.4214 | 0.2776 |
| Logistic Regression | 0.3471 | 0.1777 | 0.4215 | 0.2772 |
| KNN | 0.3449 | 0.1777 | 0.4216 | 0.2769 |
| Gradient Boosting | 0.3545 | 0.1778 | 0.4217 | 0.2766 |
| Linear Regression | 0.3608 | 0.1781 | 0.422 | 0.2755 |
| Decision Tree | 0.3589 | 0.1878 | 0.4333 | 0.2361 |
| SVM | 0.3101 | 0.1889 | 0.4347 | 0.2313 |

MAE, MSE, RMSE and R² compare the predicted probability with the 0/1 outcome; MSE is the Brier score (lower = better-calibrated probabilities).


## Step 40 · Model Comparison

![comparison](../charts/phase08_comparison.svg)

8 of 8 algorithms beat the best baseline. Candidates for tuning: **Linear Regression, Gradient Descent, KNN**.
