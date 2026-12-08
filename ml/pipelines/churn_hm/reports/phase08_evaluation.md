# H&M customer churn · Phase 8: Model Evaluation

Script: [`phase08_evaluation.py`](../phase08_evaluation.py). Generated 2026-12-07 17:35 UTC.


## Step 37 · Performance Evaluation

All eight models are scored on the **15,000 validation customers** with the thresholds tuned in Phase 7. The test customers stay untouched until Phase 10.


## Step 38 · Classification Metrics

| Algorithm | Accuracy | Precision | Recall | F1 (bought again) | ROC-AUC | Avg precision |
|---|---|---|---|---|---|---|
| Gradient Boosting | 0.8077 | 0.4531 | 0.6111 | 0.5204 | 0.8272 | 0.5112 |
| Linear Regression | 0.8009 | 0.4419 | 0.6326 | 0.5203 | 0.8253 | 0.5073 |
| Random Forest | 0.7987 | 0.4385 | 0.6388 | 0.52 | 0.8252 | 0.5081 |
| Gradient Descent | 0.8107 | 0.4584 | 0.5982 | 0.5191 | 0.8257 | 0.5105 |
| SVM | 0.8131 | 0.4626 | 0.5869 | 0.5174 | 0.8207 | 0.4906 |
| Decision Tree | 0.7847 | 0.4175 | 0.6603 | 0.5116 | 0.8195 | 0.4794 |
| Logistic Regression | 0.8135 | 0.4623 | 0.5674 | 0.5095 | 0.8197 | 0.4923 |
| KNN | 0.7953 | 0.4265 | 0.5767 | 0.4904 | 0.7984 | 0.4698 |
| Always 'churned' (majority class) (baseline) | 0.8293 | 0 | 0 | 0 | 0.5 | 0.1706 |
| Rule: bought in the last 8 weeks → buys again (baseline) | 0.7231 | 0.3396 | 0.6587 | 0.4482 | 0.6975 | 0.2982 |
| Rule: last purchase within 30 days → buys again (baseline) | 0.7774 | 0.3781 | 0.4713 | 0.4196 | 0.6559 | 0.2929 |
| RFM score (3-15), best cut-off (baseline) | 0.7549 | 0.3823 | 0.7068 | 0.4962 | 0.8117 | 0.4468 |

- **Accuracy**: share of customers classified correctly. Misleading here: 'always churned' scores 83%.
- **Precision**: of customers predicted to buy again, the share who did. **Recall**: of customers who bought again, the share the model found.
- **F1**: harmonic mean of precision and recall for 'bought again'; the headline metric.
- **ROC-AUC**: chance that a random returning customer gets a higher score than a random churner (0.5 = guessing). **Average precision**: area under the precision-recall curve, stricter when positives are rare.

![confusion Gradient Boosting](../charts/phase08_confusion_gradient_boosting.svg)

![confusion Linear Regression](../charts/phase08_confusion_linear_regression.svg)

Reading the matrix for Gradient Boosting: of 2,561 validation customers who bought again, 1,565 were found (recall 0.61); 1,889 churners were wrongly expected back. For a retention campaign the second number is the cost: vouchers sent to the wrong people.

![ROC curves](../charts/phase08_roc.svg)


## Step 39 · Regression Metrics

**(a) Churn probabilities.** MAE, MSE, RMSE and R² compare the predicted probability with the 0/1 outcome; MSE is the Brier score. Class weighting inflates the probabilities on purpose, so these numbers are worse than an unweighted model's; ranking (ROC-AUC) is what the campaign uses.

| Algorithm | MAE | MSE (Brier) | RMSE | R² |
|---|---|---|---|---|
| KNN | 0.2741 | 0.1326 | 0.3641 | 0.0638 |
| Gradient Boosting | 0.3402 | 0.173 | 0.4159 | -0.2215 |
| Random Forest | 0.346 | 0.1732 | 0.4161 | -0.2231 |
| Gradient Descent | 0.3408 | 0.1742 | 0.4174 | -0.2304 |
| Linear Regression | 0.3453 | 0.1755 | 0.4189 | -0.2395 |
| Logistic Regression | 0.3431 | 0.1768 | 0.4205 | -0.2489 |
| Decision Tree | 0.3427 | 0.177 | 0.4207 | -0.2499 |
| SVM | 0.3238 | 0.2027 | 0.4502 | -0.4315 |

**(b) A real regression task.** On the same customers, predict **how much each will spend in the next 30 days** (`spend_next_4w`, 0 for churners; scaled H&M units). Mean 0.0217, 83% zeros. Predictions below 0 are clipped to 0. (4 s)

| Spend model (validation) | MAE | MSE | RMSE | R² |
|---|---|---|---|---|
| Linear Regression (closed form, ridge) | 0.029 | 0.0057 | 0.0755 | 0.2123 |
| Gradient Descent (linear, MSE loss) | 0.029 | 0.0057 | 0.0755 | 0.2116 |
| KNN regression (k = 25) | 0.0283 | 0.0059 | 0.0766 | 0.1891 |
| Mean of training customers (baseline) | 0.0361 | 0.0072 | 0.085 | 0 |
| Same rate as the last 8 weeks (baseline) | 0.0343 | 0.0074 | 0.0861 | -0.0254 |

![spend GD loss](../charts/phase08_spend_gd_loss.svg)

Lowest error: **Linear Regression (closed form, ridge)** (R² 0.212). Gradient descent converges to almost the same weights as the closed-form solution, as it should for a convex loss. R² is modest: next-month spend is mostly *whether* a customer comes back at all, which is the classification task above.


## Step 40 · Model Comparison

![comparison](../charts/phase08_comparison.svg)

| Rank | Algorithm | Validation F1 | Validation ROC-AUC | CV F1 (mean ± std) | Predict time (val + train) |
|---|---|---|---|---|---|
| 1 | Gradient Boosting | 0.5204 | 0.8272 | 0.5007 ± 0.0092 | 1.5 s |
| 2 | Linear Regression | 0.5203 | 0.8253 | 0.5056 ± 0.0098 | 0.0 s |
| 3 | Random Forest | 0.52 | 0.8252 | 0.5007 ± 0.0080 | 29.8 s |
| 4 | Gradient Descent | 0.5191 | 0.8257 | 0.5027 ± 0.0094 | 0.0 s |
| 5 | SVM | 0.5174 | 0.8207 | 0.4895 ± 0.0099 | 0.0 s |
| 6 | Decision Tree | 0.5116 | 0.8195 | 0.4938 ± 0.0099 | 0.5 s |
| 7 | Logistic Regression | 0.5095 | 0.8197 | 0.4869 ± 0.0042 | 0.0 s |
| 8 | KNN | 0.4904 | 0.7984 | 0.4792 ± 0.0089 | 13.7 s |

KNN did not beat the best baseline (F1 0.496). Candidates for tuning (top 3 on validation F1): **Gradient Boosting, Linear Regression, Random Forest**. Cross-validation's top three are Linear Regression, Gradient Descent, Random Forest; the gaps are within the fold spread, and the 15,000-customer validation set is the larger sample, so its ranking is used.
