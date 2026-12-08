# Online Retail II customer repeat purchase · Phase 6: Model Selection

Script: [`phase06_model_selection.py`](../phase06_model_selection.py). Generated 2026-12-07 18:18 UTC.


## Step 28 · Algorithm Selection

Binary classification on tabular data (20 columns, 3,679 training customers). All eight course algorithms apply; Linear Regression is used as a linear probability model (least squares on the 0/1 label).

| Algorithm | How it works |
|---|---|
| Linear Regression | least squares on each class's 0/1 indicator (linear probability model) |
| Logistic Regression | logistic / softmax regression trained by mini-batch stochastic gradient descent |
| Gradient Descent | the same model trained by plain full-batch gradient descent |
| SVM | linear support vector machine, hinge loss |
| KNN | k nearest neighbours, distance-weighted vote |
| Decision Tree | single CART tree, Gini impurity |
| Random Forest | bagged trees with random feature subsets |
| Gradient Boosting | trees added one at a time, each fitted to the gradient of the loss (XGBoost-style) |


## Step 29 · Model Initialization

| Algorithm | Starting hyperparameters |
|---|---|
| Linear Regression | l2=1.0 |
| Logistic Regression | lr=0.3, l2=0.0001, epochs=80, batch_size=256 |
| Gradient Descent | lr=0.5, l2=0.0001, iterations=400 |
| SVM | lr=0.1, l2=0.0001, epochs=80, batch_size=256 |
| KNN | k=25, n_prototypes=3679 |
| Decision Tree | max_depth=6, min_leaf=18 |
| Random Forest | n_estimators=60, max_depth=8, min_leaf=9, max_features=4 |
| Gradient Boosting | n_estimators=80, learning_rate=0.1, max_depth=3, min_leaf=18 |


## Step 30 · Baseline Model

| Baseline (validation) | Accuracy | Precision | Recall | F1 (came back) | ROC-AUC |
|---|---|---|---|---|---|
| Always 'not back' (majority) | 0.5647 | 0 | 0 | 0 | 0.5 |
| Rule: bought in the last 90 days → back | 0.6967 | 0.697 | 0.5364 | 0.6063 | 0.6783 |

The headline metric is **F1 of 'came back'**: the shop wants to find returning (and so also non-returning) customers, not just be accurate on the larger class. A real model has to beat the simple business rule, F1 **0.606**.
