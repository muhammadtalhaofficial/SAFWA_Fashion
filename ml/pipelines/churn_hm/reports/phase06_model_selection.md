# H&M customer churn · Phase 6: Model Selection

Script: [`phase06_model_selection.py`](../phase06_model_selection.py). Generated 2026-12-07 17:31 UTC.


## Step 28 · Algorithm Selection

Binary classification on tabular data: 27 numeric inputs, 70,000 training customers. All eight course algorithms apply:

| Algorithm | How it works | Why it fits churn |
|---|---|---|
| Linear Regression | least squares on each class's 0/1 indicator (linear probability model) | fast linear benchmark; least squares on the 0/1 label (linear probability model) |
| Logistic Regression | logistic / softmax regression trained by mini-batch stochastic gradient descent | the standard model for a yes/no outcome; gives probabilities, coefficients are readable |
| Gradient Descent | the same model trained by plain full-batch gradient descent | the same logistic model trained by plain gradient descent, to show the optimiser at work |
| SVM | linear support vector machine, hinge loss | maximum-margin linear separator; robust when classes overlap |
| KNN | k nearest neighbours, distance-weighted vote | customers who behave alike churn alike; no training, but slow to predict |
| Decision Tree | single CART tree, Gini impurity | readable if-then rules such as 'no purchase in 8 weeks and one-time buyer' |
| Random Forest | bagged trees with random feature subsets | many decorrelated trees: lower variance than one tree |
| Gradient Boosting | trees added one at a time, each fitted to the gradient of the loss (XGBoost-style) | usually the strongest on tabular data; captures interactions (recency × frequency) |


## Step 29 · Model Initialization

| Algorithm | Starting hyperparameters |
|---|---|
| Linear Regression | l2=1.0 |
| Logistic Regression | lr=0.3, l2=0.0001, epochs=80, batch_size=256 |
| Gradient Descent | lr=0.5, l2=0.0001, iterations=400 |
| SVM | lr=0.1, l2=0.0001, epochs=80, batch_size=256 |
| KNN | k=25, n_prototypes=8000 |
| Decision Tree | max_depth=6, min_leaf=350 |
| Random Forest | n_estimators=60, max_depth=8, min_leaf=175, max_features=4 |
| Gradient Boosting | n_estimators=80, learning_rate=0.1, max_depth=3, min_leaf=350 |

Starting values are common defaults scaled to the data size (minimum leaf size grows with the number of rows; KNN compares against 8,000 stored training customers to keep prediction time reasonable). They are tuned in Phase 9.


## Step 30 · Baseline Model

| Baseline (validation) | Accuracy | Precision | Recall | F1 (bought again) | ROC-AUC |
|---|---|---|---|---|---|
| Always 'churned' (majority class) | 0.8293 | 0 | 0 | 0 | 0.5 |
| Rule: bought in the last 8 weeks → buys again | 0.7231 | 0.3396 | 0.6587 | 0.4482 | 0.6975 |
| Rule: last purchase within 30 days → buys again | 0.7774 | 0.3781 | 0.4713 | 0.4196 | 0.6559 |
| RFM score (3-15), best cut-off | 0.7549 | 0.3823 | 0.7068 | 0.4962 | 0.8117 |

The majority rule shows why accuracy is the wrong headline: it is 83% 'accurate' and finds nobody. The headline metric is **F1 of 'bought again'** (balance of finding returning customers and being right about them), with **ROC-AUC** (ranking quality) as the second. RFM scoring is what retailers use without machine learning; the best baseline is **RFM score (3-15), best cut-off** (F1 0.496, ROC-AUC 0.812). Every model must beat it to be worth deploying.
