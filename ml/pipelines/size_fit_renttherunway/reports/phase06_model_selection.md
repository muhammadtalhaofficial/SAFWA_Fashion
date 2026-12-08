# RentTheRunway clothing fit · Phase 6: Model Selection

Script: [`phase06_model_selection.py`](../phase06_model_selection.py). Generated 2026-12-07 16:50 UTC.


## Step 28 · Algorithm Selection

The task is supervised **multi-class classification** on tabular data (70 numeric columns after encoding, 125k training rows, imbalanced classes). The eight algorithms from the course are all applicable; they cover linear, distance-based and tree-based families, so the comparison shows which kind of model suits the problem.

| Algorithm | Family | Why it suits this task | Needs scaled inputs |
|---|---|---|---|
| Linear Regression | linear | the simplest learned model; shows what a straight-line fit can do | yes |
| Logistic Regression | linear | the standard probabilistic classifier; weights are readable | yes |
| Gradient Descent | linear (optimiser) | same model as Logistic Regression but trained with full-batch gradient descent, to show the optimisation itself | yes |
| SVM | linear, margin-based | maximises the margin between classes; robust with many one-hot columns | yes |
| KNN | instance-based | 'people with bodies like yours found this size...': matches the problem's intuition | yes |
| Decision Tree | tree | learns thresholds and interactions on its own; easy to explain | no |
| Random Forest | tree ensemble | averages many trees to cut the variance of a single tree | no |
| Gradient Boosting | tree ensemble | usually the strongest on tabular data; corrects its own mistakes | no |

Pandas, scikit-learn and XGBoost cannot run on this machine (Windows Application Control), so every algorithm is implemented from scratch in NumPy (`ml/common/np_ml.py`, `models.py`). The Gradient Boosting implementation follows the XGBoost idea: shallow trees fitted to the gradient of the loss, with histogram binning.


## Step 29 · Model Initialization

| Algorithm | Implementation | Starting hyperparameters |
|---|---|---|
| Linear Regression | least squares on each class's 0/1 indicator (linear probability model) | l2=1.0 |
| Logistic Regression | softmax regression trained by mini-batch stochastic gradient descent | lr=0.3, l2=0.0001, epochs=60, batch_size=2048 |
| Gradient Descent | softmax regression trained by plain full-batch gradient descent | lr=0.5, l2=0.0001, iterations=300 |
| SVM | linear support vector machine, one-vs-rest hinge loss | lr=0.1, l2=0.0001, epochs=60, batch_size=2048 |
| KNN | k nearest neighbours over 8,000 class-balanced prototypes | k=25, n_prototypes=8000 |
| Decision Tree | single CART tree, Gini impurity | max_depth=12, min_leaf=250 |
| Random Forest | bagged trees with random feature subsets | n_estimators=25, max_depth=14, min_leaf=120, max_features=8 |
| Gradient Boosting | trees added one at a time, each correcting the last (XGBoost-style) | n_estimators=80, learning_rate=0.2, max_depth=3, min_leaf=300 |

Starting values are standard defaults scaled to the data size (e.g. a minimum leaf size of a few hundred rows for 125k training rows). Phase 9 searches around them.


## Step 30 · Baseline Model

| Baseline (validation set) | Accuracy | Macro F1 | Balanced accuracy | ROC-AUC |
|---|---|---|---|---|
| Always 'fit' (majority class) | 0.7266 | 0.2805 | 0.3333 | 0.5 |
| Random guess in training proportions | 0.5659 | 0.3317 | 0.3317 | 0.5 |

The majority baseline shows why accuracy is the wrong yardstick here: it is about 73% accurate while never predicting 'small' or 'large'. A useful model has to beat a macro F1 of about 0.28 and a ROC-AUC of 0.5.
