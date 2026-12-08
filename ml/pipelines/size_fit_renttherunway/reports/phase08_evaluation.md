# RentTheRunway clothing fit · Phase 8: Model Evaluation

Script: [`phase08_evaluation.py`](../phase08_evaluation.py). Generated 2026-12-07 18:01 UTC.


## Step 37 · Performance Evaluation

All eight models are scored on the **validation set** (26,883 rows they never trained on), with the decision thresholds from Phase 7. The test set stays locked until Phase 10, so choices made here cannot leak into the final score.


## Step 38 · Classification Metrics

| Algorithm | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | F1 (weighted) | ROC-AUC |
|---|---|---|---|---|---|---|
| Gradient Boosting | 0.613 | 0.4353 | 0.4412 | 0.4366 | 0.6188 | 0.6366 |
| Random Forest | 0.6177 | 0.4295 | 0.432 | 0.4305 | 0.6193 | 0.628 |
| Gradient Descent | 0.6205 | 0.4312 | 0.4284 | 0.4278 | 0.6209 | 0.6213 |
| Logistic Regression | 0.614 | 0.4253 | 0.4289 | 0.4262 | 0.6166 | 0.6208 |
| Decision Tree | 0.6052 | 0.4227 | 0.4277 | 0.4239 | 0.611 | 0.6184 |
| Linear Regression | 0.5779 | 0.4175 | 0.4382 | 0.4236 | 0.5959 | 0.6175 |
| SVM | 0.5879 | 0.4196 | 0.4123 | 0.3969 | 0.5922 | 0.6009 |
| KNN | 0.5959 | 0.3872 | 0.3871 | 0.3871 | 0.5955 | 0.571 |
| Always 'fit' (majority class) (baseline) | 0.7266 | 0.2422 | 0.3333 | 0.2805 | 0.6115 | 0.5 |
| Random guess in training proportions (baseline) | 0.5659 | 0.3317 | 0.3317 | 0.3317 | 0.5652 | 0.5 |

- **Accuracy**: share of rentals predicted correctly. Misleading here (always 'fit' scores 73%).
- **Precision** (per class): of the rentals predicted 'small', how many really were small.
- **Recall** (per class): of the rentals that really were small, how many the model caught.
- **F1**: harmonic mean of precision and recall. **Macro F1** averages the three classes equally and is the headline metric, because a size advisor is only useful if it catches 'small' and 'large'.
- **ROC-AUC**: chance that the model ranks a random positive above a random negative (one class against the rest, averaged); 0.5 is guessing, 1.0 perfect.

Per-class detail for the best model, **Gradient Boosting**:

| Class | Precision | Recall | F1 | Support | ROC-AUC (one vs rest) |
|---|---|---|---|---|---|
| small | 0.2972 | 0.2722 | 0.2842 | 3,765 | 0.6664 |
| fit | 0.7585 | 0.7328 | 0.7454 | 19,532 | 0.5918 |
| large | 0.2502 | 0.3185 | 0.2802 | 3,586 | 0.6515 |

![confusion matrix Gradient Boosting](../charts/phase08_confusion_gradient_boosting.svg)

![confusion matrix Random Forest](../charts/phase08_confusion_random_forest.svg)

![ROC curves](../charts/phase08_roc_large.svg)


## Step 39 · Regression Metrics

This is a classification task, so MAE, MSE, RMSE and R² do not apply to the class labels. They do apply to the **predicted probabilities**, compared with the actual outcome written as 0/1 per class. MSE here is the Brier score, a standard measure of how good probabilities are. (A true regression task, next-month spend per customer, is evaluated with the same four metrics in `ml/pipelines/churn_hm/phase08_evaluation.py`.)

| Algorithm | MAE | MSE (Brier) | RMSE | R² |
|---|---|---|---|---|
| KNN | 0.3495 | 0.1682 | 0.4102 | 0.243 |
| Random Forest | 0.4279 | 0.2164 | 0.4652 | 0.0262 |
| Gradient Boosting | 0.4237 | 0.217 | 0.4658 | 0.0237 |
| Logistic Regression | 0.4267 | 0.2197 | 0.4688 | 0.0112 |
| Gradient Descent | 0.4292 | 0.22 | 0.469 | 0.0102 |
| Decision Tree | 0.4254 | 0.2209 | 0.47 | 0.0058 |
| Linear Regression | 0.4301 | 0.2213 | 0.4704 | 0.0042 |
| SVM | 0.4437 | 0.2224 | 0.4716 | -0.0009 |


## Step 40 · Model Comparison

![model comparison](../charts/phase08_comparison.svg)

| Rank | Algorithm | Validation macro F1 | 5-fold CV macro F1 | ROC-AUC | Validation log loss |
|---|---|---|---|---|---|
| 1 | Gradient Boosting | 0.4366 | 0.432 ± 0.007 | 0.6366 | 1.051 |
| 2 | Random Forest | 0.4305 | 0.427 ± 0.007 | 0.628 | 1.052 |
| 3 | Gradient Descent | 0.4278 | 0.429 ± 0.008 | 0.6213 | 1.066 |
| 4 | Logistic Regression | 0.4262 | 0.423 ± 0.010 | 0.6208 | 1.06 |
| 5 | Decision Tree | 0.4239 | 0.410 ± 0.005 | 0.6184 | 1.064 |
| 6 | Linear Regression | 0.4236 | 0.427 ± 0.006 | 0.6175 | 1.074 |
| 7 | SVM | 0.3969 | 0.400 ± 0.013 | 0.6009 | 1.098 |
| 8 | KNN | 0.3871 | 0.392 ± 0.007 | 0.571 | 1.099 |

Every model beats the best baseline (0.332). The top 3 on validation macro F1, **Gradient Boosting, Random Forest, Gradient Descent**, go to hyperparameter tuning in Phase 9. Cross-validation ranks the top three as Gradient Boosting, Gradient Descent, Linear Regression; the differences are within the fold-to-fold spread, so the validation ranking is used.
