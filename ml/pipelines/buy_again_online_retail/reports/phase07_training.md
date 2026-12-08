# Online Retail II customer repeat purchase · Phase 7: Model Training

Script: [`phase07_training.py`](../phase07_training.py). Generated 2026-12-07 18:18 UTC.


## Step 31 · Model Training

| Algorithm | Training time |
|---|---|
| Linear Regression | 0.00 s |
| Logistic Regression | 0.15 s |
| Gradient Descent | 0.23 s |
| SVM | 0.07 s |
| KNN | 0.00 s |
| Decision Tree | 0.07 s |
| Random Forest | 1.64 s |
| Gradient Boosting | 1.00 s |


## Step 32 · Prediction Generation

| Customer | P(came back), Logistic | P(came back), Boosting | Actual |
|---|---|---|---|
| 18043 | 0.53 | 0.574 | came back |
| 12898 | 0.134 | 0.145 | not back |
| 12405 | 0.563 | 0.392 | not back |
| 17819 | 0.711 | 0.778 | came back |
| 13789 | 0.289 | 0.301 | not back |
| 13022 | 0.18 | 0.15 | not back |


## Step 33 · Loss Calculation

Binary cross-entropy (log loss); guessing the training share scores 0.6847.

| Algorithm | Training loss | Validation loss | Gap |
|---|---|---|---|
| Random Forest | 0.4716 | 0.5269 | 0.0553 |
| Gradient Descent | 0.5391 | 0.529 | -0.0101 |
| Logistic Regression | 0.5393 | 0.5294 | -0.0099 |
| Gradient Boosting | 0.4925 | 0.5316 | 0.0391 |
| Linear Regression | 0.5475 | 0.5419 | -0.0056 |
| Decision Tree | 0.5088 | 0.5511 | 0.0423 |
| SVM | 0.5916 | 0.579 | -0.0126 |
| KNN | 0 | 0.5897 | 0.5897 |


## Step 34 · Optimization

![gradient descent loss](../charts/phase07_gd_loss.svg)

![SGD loss](../charts/phase07_sgd_loss.svg)

Gradient descent repeats **w ← w − η ∂L/∂w**: loss 0.6931 → 0.5399 over 400 iterations. Mini-batch SGD gets there in 80 passes over the data by taking a step per batch. Trees are grown greedily (best Gini split per node); boosting fits each new tree to the loss gradient.


## Step 35 · Parameter Tuning

The cut-off on P(came back) is tuned on validation (0.05 to 0.95) to maximise F1 instead of using 0.5:

| Algorithm | Threshold | Validation F1 at 0.5 | At tuned threshold |
|---|---|---|---|
| Linear Regression | 0.48 | 0.6997 | 0.7112 |
| Logistic Regression | 0.47 | 0.6932 | 0.7049 |
| Gradient Descent | 0.47 | 0.6987 | 0.7087 |
| SVM | 0.37 | 0.6918 | 0.6996 |
| KNN | 0.36 | 0.6819 | 0.7066 |
| Decision Tree | 0.29 | 0.6537 | 0.6832 |
| Random Forest | 0.47 | 0.6976 | 0.7066 |
| Gradient Boosting | 0.49 | 0.6921 | 0.6986 |


## Step 36 · Cross-Validation

5-fold cross-validation on the training customers (train on four folds, score the fifth):

| Algorithm | Mean F1 | Std | Per fold |
|---|---|---|---|
| Linear Regression | 0.699 | 0.0156 | 0.706 0.709 0.679 0.719 0.683 |
| Gradient Descent | 0.6984 | 0.0165 | 0.699 0.711 0.678 0.721 0.683 |
| SVM | 0.6984 | 0.013 | 0.705 0.716 0.683 0.705 0.684 |
| KNN | 0.6956 | 0.0145 | 0.720 0.692 0.701 0.690 0.676 |
| Logistic Regression | 0.6954 | 0.0181 | 0.701 0.713 0.678 0.715 0.671 |
| Random Forest | 0.6904 | 0.0107 | 0.697 0.704 0.681 0.695 0.675 |
| Gradient Boosting | 0.6867 | 0.0146 | 0.697 0.704 0.662 0.691 0.679 |
| Decision Tree | 0.6773 | 0.0117 | 0.655 0.680 0.686 0.688 0.677 |
