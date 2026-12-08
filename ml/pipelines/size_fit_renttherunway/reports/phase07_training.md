# RentTheRunway clothing fit · Phase 7: Model Training

Script: [`phase07_training.py`](../phase07_training.py). Generated 2026-12-07 16:55 UTC.


## Step 31 · Model Training

Each algorithm learned from the 125,455 training rows, with the class weights from step 24 (small 2.38, fit 0.46, large 2.50).

| Algorithm | Training time | Hyperparameters |
|---|---|---|
| Linear Regression | 0.1 s | l2=1.0 |
| Logistic Regression | 12.0 s | lr=0.3, l2=0.0001, epochs=60, batch_size=2048 |
| Gradient Descent | 16.9 s | lr=0.5, l2=0.0001, iterations=300 |
| SVM | 7.7 s | lr=0.1, l2=0.0001, epochs=60, batch_size=2048 |
| KNN | 0.0 s | k=25, n_prototypes=8000 |
| Decision Tree | 7.9 s | max_depth=12, min_leaf=250 |
| Random Forest | 31.4 s | n_estimators=25, max_depth=14, min_leaf=120, max_features=8 |
| Gradient Boosting | 310.2 s | n_estimators=80, learning_rate=0.2, max_depth=3, min_leaf=300 |


## Step 32 · Prediction Generation

Every model outputs a probability for each class; the predicted class is the largest one. First five validation rows, Gradient Boosting:

| Row | P(small) | P(fit) | P(large) | Predicted | Actual |
|---|---|---|---|---|---|
| 1 | 0.134 | 0.32 | 0.546 | large | fit |
| 2 | 0.366 | 0.355 | 0.279 | small | large |
| 3 | 0.34 | 0.369 | 0.292 | fit | fit |
| 4 | 0.235 | 0.424 | 0.341 | fit | large |
| 5 | 0.751 | 0.173 | 0.076 | small | fit |


## Step 33 · Loss Calculation

Loss = cross-entropy (log loss), −mean log P(actual class). Lower is better; a large gap between validation and training loss is a sign of overfitting. (Guessing the class shares gives 0.7761.)

| Algorithm | Training loss | Validation loss | Gap |
|---|---|---|---|
| Gradient Boosting | 1.041 | 1.051 | 0.0097 |
| Random Forest | 1.037 | 1.052 | 0.015 |
| Logistic Regression | 1.052 | 1.06 | 0.008 |
| Decision Tree | 1.047 | 1.064 | 0.0171 |
| Gradient Descent | 1.059 | 1.066 | 0.0069 |
| Linear Regression | 1.066 | 1.074 | 0.0083 |
| SVM | 1.097 | 1.099 | 0.0012 |
| KNN | 1.01 | 1.099 | 0.0893 |


## Step 34 · Optimization

Logistic Regression, Gradient Descent and SVM have no closed-form solution; they start from zero weights and repeatedly step against the gradient of the loss: **w ← w − learning rate × ∂loss/∂w** (plus a small L2 penalty that keeps weights from growing without limit).

| Model | Optimiser | Steps | Loss at start | Loss at end |
|---|---|---|---|---|
| Gradient Descent | full-batch gradient descent | 300 iterations | 1.099 | 1.029 |
| Logistic Regression | mini-batch SGD (2,048 rows per step) | 60 epochs | 1.041 | 1.028 |
| SVM | mini-batch sub-gradient descent on hinge loss | 60 epochs | 2.029 | 2.022 |

![gradient descent loss](../charts/phase07_gd_loss.svg)

![SGD loss](../charts/phase07_sgd_loss.svg)

![SVM loss](../charts/phase07_svm_loss.svg)

Linear Regression is solved exactly (normal equations); the tree models are optimised greedily, choosing at each node the split that most reduces impurity, and Gradient Boosting fits each new tree to the gradient of the log loss.


## Step 35 · Parameter Tuning

Each model's probabilities are multiplied by a per-class weight before taking the largest. The weights for 'small' and 'large' are searched from 0.4 to 3.0 on the **validation** set to maximise macro F1 ('fit' stays 1). This moves the decision boundary without retraining. (Hyperparameters of the algorithms themselves are tuned in Phase 9.)

| Algorithm | Weights (small, fit, large) | Validation macro F1 before | After |
|---|---|---|---|
| Linear Regression | 0.7, 1.0, 0.7 | 0.3128 | 0.4236 |
| Logistic Regression | 0.7, 1.0, 0.6 | 0.3349 | 0.4262 |
| Gradient Descent | 0.6, 1.0, 0.7 | 0.3314 | 0.4278 |
| SVM | 0.9, 1.0, 0.9 | 0.2895 | 0.3969 |
| KNN | 1.3, 1.0, 1.3 | 0.3683 | 0.3871 |
| Decision Tree | 0.6, 1.0, 0.7 | 0.3304 | 0.4239 |
| Random Forest | 0.7, 1.0, 0.7 | 0.3397 | 0.4305 |
| Gradient Boosting | 0.6, 1.0, 0.7 | 0.3581 | 0.4366 |


## Step 36 · Cross-Validation

5-fold cross-validation on a stratified sample of 30,001 training rows (the full set would take hours for the slower models): train on 4 folds, score macro F1 on the fifth, repeat. A small standard deviation means the result does not depend on which rows happen to be in the split.

| Algorithm | Mean macro F1 | Std | Per fold |
|---|---|---|---|
| Gradient Boosting | 0.4324 | 0.0068 | 0.428 0.430 0.443 0.424 0.437 |
| Gradient Descent | 0.4286 | 0.0079 | 0.417 0.434 0.440 0.424 0.428 |
| Linear Regression | 0.4274 | 0.0064 | 0.418 0.424 0.437 0.430 0.428 |
| Random Forest | 0.4271 | 0.0067 | 0.423 0.430 0.438 0.419 0.425 |
| Logistic Regression | 0.4232 | 0.0097 | 0.423 0.431 0.436 0.410 0.416 |
| Decision Tree | 0.41 | 0.005 | 0.408 0.411 0.417 0.402 0.412 |
| SVM | 0.4001 | 0.0135 | 0.420 0.391 0.397 0.382 0.410 |
| KNN | 0.3923 | 0.0067 | 0.385 0.385 0.392 0.396 0.403 |
