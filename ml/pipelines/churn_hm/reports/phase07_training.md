# H&M customer churn · Phase 7: Model Training

Script: [`phase07_training.py`](../phase07_training.py). Generated 2026-12-07 17:31 UTC.


## Step 31 · Model Training

| Algorithm | Training time | Hyperparameters |
|---|---|---|
| Linear Regression | 0.0 s | l2=1.0 |
| Logistic Regression | 4.2 s | lr=0.3, l2=0.0001, epochs=80, batch_size=256 |
| Gradient Descent | 7.9 s | lr=0.5, l2=0.0001, iterations=400 |
| SVM | 3.0 s | lr=0.1, l2=0.0001, epochs=80, batch_size=256 |
| KNN | 0.0 s | k=25, n_prototypes=8000 |
| Decision Tree | 0.5 s | max_depth=6, min_leaf=350 |
| Random Forest | 7.5 s | n_estimators=60, max_depth=8, min_leaf=175, max_features=4 |
| Gradient Boosting | 19.4 s | n_estimators=80, learning_rate=0.1, max_depth=3, min_leaf=350 |

Every model learns from the same 70,000 training customers, each weighted by its class weight (Phase 4) so that the 17% who buy again count as much as the 83% who do not.


## Step 32 · Prediction Generation

| Customer | Days since last | Visits last 8w | P, Logistic | P, Boosting | P, Forest | Actual |
|---|---|---|---|---|---|---|
| #72944 | 567 | 0 | 0.112 | 0.127 | 0.168 | churned |
| #1124991 | 2 | 4 | 0.944 | 0.947 | 0.914 | bought again |
| #686082 | 23 | 3 | 0.83 | 0.814 | 0.766 | churned |
| #121065 | 506 | 0 | 0.163 | 0.239 | 0.365 | churned |
| #185583 | 38 | 1 | 0.659 | 0.704 | 0.703 | bought again |
| #305843 | 107 | 0 | 0.251 | 0.186 | 0.186 | churned |
| #370795 | 396 | 0 | 0.342 | 0.4 | 0.388 | churned |
| #60944 | 458 | 0 | 0.082 | 0.112 | 0.11 | churned |

Each model outputs P(bought again) per customer; churn risk = 1 − P. Class weighting shifts the probabilities up (the model sees a balanced world), so the threshold is tuned in step 35 rather than fixed at 0.5.


## Step 33 · Loss Calculation

Binary cross-entropy L = −mean(y·log p + (1 − y)·log(1 − p)). Guessing the training share for everyone scores 0.4570 on validation. (The class-weighted models are optimised for a balanced world, so their unweighted log loss is higher than their ranking quality suggests; ROC-AUC in Phase 8 is unaffected.)

| Algorithm | Training loss | Validation loss | Gap (overfitting) |
|---|---|---|---|
| Random Forest | 0.508 | 0.5151 | 0.0071 |
| Gradient Boosting | 0.5092 | 0.5151 | 0.0059 |
| Gradient Descent | 0.5137 | 0.5179 | 0.0042 |
| Logistic Regression | 0.5147 | 0.5203 | 0.0056 |
| Linear Regression | 0.5181 | 0.523 | 0.0049 |
| Decision Tree | 0.5175 | 0.524 | 0.0065 |
| KNN | 0.4694 | 0.5489 | 0.0795 |
| SVM | 0.6097 | 0.6178 | 0.0081 |


## Step 34 · Optimization

![gradient descent loss](../charts/phase07_gd_loss.svg)

![SGD loss](../charts/phase07_sgd_loss.svg)

Gradient descent repeats **w ← w − η·∂L/∂w** over all training customers: loss 0.6931 → 0.5105 in 400 iterations. Mini-batch SGD takes a step after every batch of 256 customers and reaches a similar loss in 80 passes. The SVM minimises hinge loss the same way. Trees are not fitted by gradients: each node takes the split with the largest drop in Gini impurity (histogram of 32 bins per feature); the forest averages trees grown on bootstrap samples; boosting fits each new tree to the gradient of the log loss of the trees before it.


## Step 35 · Parameter Tuning

The decision threshold on P(bought again) is a parameter of the decision, not of the model. It is searched from 0.05 to 0.95 on validation to maximise F1:

| Algorithm | Tuned threshold | Validation F1 at 0.5 | At tuned threshold |
|---|---|---|---|
| Linear Regression | 0.62 | 0.4892 | 0.5203 |
| Logistic Regression | 0.67 | 0.4875 | 0.5095 |
| Gradient Descent | 0.66 | 0.4944 | 0.5191 |
| SVM | 0.81 | 0.484 | 0.5174 |
| KNN | 0.46 | 0.4832 | 0.4904 |
| Decision Tree | 0.59 | 0.4889 | 0.5116 |
| Random Forest | 0.63 | 0.495 | 0.52 |
| Gradient Boosting | 0.66 | 0.4936 | 0.5204 |


## Step 36 · Cross-Validation

5-fold cross-validation: 20,000 training customers are cut into five folds; each model is trained on four and scored on the fifth, five times. (All eight models on all 70,000 customers five times would take hours with the from-scratch implementations; 20,000 customers keep about 3,400 positives per run, enough for a stable estimate.) The spread shows how much a score depends on which customers are seen.

| Algorithm | CV F1 mean | Std | CV ROC-AUC mean | Per-fold F1 |
|---|---|---|---|---|
| Linear Regression | 0.5056 | 0.0098 | 0.8174 | 0.502 0.516 0.504 0.490 0.516 |
| Gradient Descent | 0.5027 | 0.0094 | 0.8176 | 0.501 0.519 0.498 0.491 0.505 |
| Random Forest | 0.5007 | 0.008 | 0.8157 | 0.495 0.510 0.500 0.490 0.509 |
| Gradient Boosting | 0.5007 | 0.0092 | 0.8174 | 0.495 0.513 0.503 0.486 0.506 |
| Decision Tree | 0.4938 | 0.0099 | 0.8101 | 0.491 0.502 0.479 0.490 0.507 |
| SVM | 0.4895 | 0.0099 | 0.8106 | 0.479 0.497 0.496 0.476 0.500 |
| Logistic Regression | 0.4869 | 0.0042 | 0.8142 | 0.486 0.492 0.491 0.484 0.481 |
| KNN | 0.4792 | 0.0089 | 0.7957 | 0.466 0.486 0.474 0.478 0.491 |
