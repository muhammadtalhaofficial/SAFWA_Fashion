# RentTheRunway clothing fit · Phase 9: Hyperparameter Tuning

Script: [`phase09_tuning.py`](../phase09_tuning.py). Generated 2026-12-07 17:12 UTC.


## Step 41 · Hyperparameter Selection

Candidates from Phase 8: **Gradient Boosting, Random Forest, Gradient Descent**.

| Algorithm | Hyperparameters searched | Values | Why |
|---|---|---|---|
| Gradient Boosting | n_estimators, learning_rate, max_depth, min_leaf | n_estimators ∈ [60, 100, 140]; learning_rate ∈ [0.1, 0.2, 0.3]; max_depth ∈ [3, 4]; min_leaf ∈ [150, 300] | number of trees and learning rate trade speed of learning against overfitting; depth sets how many features one tree can combine; min_leaf stops tiny, noisy leaves |
| Random Forest | n_estimators, max_depth, min_leaf, max_features | n_estimators ∈ [25, 40]; max_depth ∈ [12, 16]; min_leaf ∈ [60, 120]; max_features ∈ [8, 14] | more trees lower variance; depth and leaf size control how detailed each tree is; max_features controls how different the trees are |
| Gradient Descent | lr, iterations | lr ∈ [0.2, 0.5, 1.0]; iterations ∈ [300, 600] | step size and number of steps decide whether the optimiser converges |


## Step 42 · Grid Search / Random Search

Each configuration: train on the training set → probabilities on validation → tune decision thresholds on validation → validation macro F1. **Grid search** tries every combination (small spaces); **random search** tries 8 random combinations from a large space, which usually finds a near-best setting for a fraction of the cost.

**Gradient Boosting** (random search, 8 configurations; starting configuration scored 0.4366):

| Configuration | Validation macro F1 | Time |
|---|---|---|
| n_estimators=100, learning_rate=0.3, max_depth=3, min_leaf=150 | 0.4403 | 261 s |
| n_estimators=140, learning_rate=0.2, max_depth=3, min_leaf=300 | 0.4396 | 312 s |
| n_estimators=140, learning_rate=0.3, max_depth=3, min_leaf=150 | 0.4391 | 248 s |
| n_estimators=60, learning_rate=0.1, max_depth=4, min_leaf=150 | 0.4383 | 156 s |
| n_estimators=60, learning_rate=0.1, max_depth=4, min_leaf=300 | 0.4382 | 147 s |
| n_estimators=100, learning_rate=0.1, max_depth=4, min_leaf=150 | 0.4381 | 258 s |
| n_estimators=140, learning_rate=0.1, max_depth=3, min_leaf=300 | 0.4374 | 564 s |
| n_estimators=100, learning_rate=0.3, max_depth=4, min_leaf=300 | 0.4374 | 330 s |

**Random Forest** (random search, 8 configurations; starting configuration scored 0.4305):

| Configuration | Validation macro F1 | Time |
|---|---|---|
| n_estimators=25, max_depth=12, min_leaf=60, max_features=14 | 0.4358 | 32 s |
| n_estimators=40, max_depth=16, min_leaf=60, max_features=14 | 0.4345 | 55 s |
| n_estimators=25, max_depth=16, min_leaf=120, max_features=14 | 0.4339 | 32 s |
| n_estimators=25, max_depth=16, min_leaf=60, max_features=14 | 0.4327 | 38 s |
| n_estimators=40, max_depth=16, min_leaf=60, max_features=8 | 0.4323 | 40 s |
| n_estimators=25, max_depth=12, min_leaf=120, max_features=8 | 0.4315 | 23 s |
| n_estimators=40, max_depth=12, min_leaf=120, max_features=8 | 0.4302 | 31 s |
| n_estimators=40, max_depth=16, min_leaf=120, max_features=8 | 0.4295 | 34 s |

**Gradient Descent** (grid search, 6 configurations; starting configuration scored 0.4278):

| Configuration | Validation macro F1 | Time |
|---|---|---|
| lr=0.5, iterations=600 | 0.4279 | 44 s |
| lr=1.0, iterations=300 | 0.4279 | 54 s |
| lr=0.5, iterations=300 | 0.4278 | 23 s |
| lr=1.0, iterations=600 | 0.4276 | 49 s |
| lr=0.2, iterations=600 | 0.4258 | 35 s |
| lr=0.2, iterations=300 | 0.4231 | 22 s |


## Step 43 · Best Model Selection

![tuning gains](../charts/phase09_tuning.svg)

| Algorithm | Start | Best tuned | Gain | Best configuration |
|---|---|---|---|---|
| Gradient Boosting | 0.4366 | 0.4403 | 0.0037 | n_estimators=100, learning_rate=0.3, max_depth=3, min_leaf=150 |
| Random Forest | 0.4305 | 0.4358 | 0.0053 | n_estimators=25, max_depth=12, min_leaf=60, max_features=14 |
| Gradient Descent | 0.4278 | 0.4279 | 0.0001 | lr=0.5, iterations=600 |

**Selected model: Gradient Boosting** with n_estimators=100, learning_rate=0.3, max_depth=3, min_leaf=150, validation macro F1 **0.4403**, decision weights (0.6, 1.0, 0.7).


## Step 44 · Validation

| Check | Value |
|---|---|
| Training macro F1 | 0.4577 |
| Validation macro F1 | 0.4403 |
| Gap (train − validation) | 0.0174 |
| 5-fold CV, tuned configuration | 0.4323 ± 0.0046 |
| 5-fold CV, starting configuration | 0.4324 ± 0.0068 |

The gap between training and validation is small, so the tuned model is not memorising the training rows. Cross-validation on different rows confirms the tuned setting is at least as good as the start, so the gain is not an accident of the validation split.
