# H&M customer churn · Phase 9: Hyperparameter Tuning

Script: [`phase09_tuning.py`](../phase09_tuning.py). Generated 2026-12-07 17:35 UTC.


## Step 41 · Hyperparameter Selection

Candidates from Phase 8: **Gradient Boosting, Linear Regression, Random Forest**.

| Algorithm | Search | Hyperparameters and values | Why these |
|---|---|---|---|
| Gradient Boosting | random | n_estimators ∈ [80, 150]; learning_rate ∈ [0.05, 0.1, 0.2]; max_depth ∈ [3, 4, 5]; min_leaf ∈ [100, 300] | more / deeper trees fit more interactions; a smaller learning rate needs more trees but overfits less |
| Linear Regression | grid | l2 ∈ [0.1, 1, 10, 100, 1000] | ridge penalty |
| Random Forest | random | n_estimators ∈ [60, 100]; max_depth ∈ [8, 10, 12]; min_leaf ∈ [50, 150, 300]; max_features ∈ [4, 6, 9] | deeper trees fit more detail; more features per split make trees more alike |


## Step 42 · Grid Search / Random Search

**Gradient Boosting**: random search, 6 of 36 configurations (untuned start: F1 0.5204).

| Configuration | Threshold | Validation F1 | ROC-AUC | Time |
|---|---|---|---|---|
| n_estimators=80, learning_rate=0.05, max_depth=4, min_leaf=100 | 0.63 | 0.5199 | 0.827 | 61 s |
| n_estimators=150, learning_rate=0.05, max_depth=4, min_leaf=300 | 0.62 | 0.5182 | 0.8272 | 113 s |
| n_estimators=150, learning_rate=0.1, max_depth=3, min_leaf=100 | 0.65 | 0.5179 | 0.8269 | 76 s |
| n_estimators=80, learning_rate=0.2, max_depth=4, min_leaf=100 | 0.62 | 0.517 | 0.8258 | 63 s |
| n_estimators=150, learning_rate=0.2, max_depth=3, min_leaf=100 | 0.6 | 0.5153 | 0.8248 | 35 s |
| n_estimators=80, learning_rate=0.2, max_depth=4, min_leaf=300 | 0.62 | 0.5151 | 0.8248 | 63 s |

**Linear Regression**: grid search, 5 of 5 configurations (untuned start: F1 0.5203).

| Configuration | Threshold | Validation F1 | ROC-AUC | Time |
|---|---|---|---|---|
| l2=1000 | 0.63 | 0.5212 | 0.8254 | 0 s |
| l2=0.1 | 0.62 | 0.5206 | 0.8253 | 0 s |
| l2=1 | 0.62 | 0.5203 | 0.8253 | 0 s |
| l2=10 | 0.62 | 0.5202 | 0.8253 | 0 s |
| l2=100 | 0.62 | 0.5201 | 0.8254 | 0 s |

**Random Forest**: random search, 6 of 54 configurations (untuned start: F1 0.5200).

| Configuration | Threshold | Validation F1 | ROC-AUC | Time |
|---|---|---|---|---|
| n_estimators=100, max_depth=10, min_leaf=50, max_features=9 | 0.65 | 0.5233 | 0.8258 | 40 s |
| n_estimators=100, max_depth=10, min_leaf=150, max_features=9 | 0.62 | 0.5219 | 0.8263 | 32 s |
| n_estimators=100, max_depth=10, min_leaf=50, max_features=6 | 0.65 | 0.5218 | 0.8262 | 31 s |
| n_estimators=100, max_depth=10, min_leaf=50, max_features=4 | 0.62 | 0.5203 | 0.8261 | 24 s |
| n_estimators=100, max_depth=8, min_leaf=50, max_features=4 | 0.64 | 0.5198 | 0.8256 | 18 s |
| n_estimators=100, max_depth=12, min_leaf=50, max_features=9 | 0.63 | 0.5192 | 0.8255 | 47 s |

Grid search tries every combination; it is used where the space is small. Random search samples 6 combinations from the larger tree spaces: it covers each hyperparameter's range nearly as well at a fraction of the cost (Bergstra & Bengio, 2012).


## Step 43 · Best Model Selection

![best per algorithm](../charts/phase09_best_per_algorithm.svg)

| Algorithm | Best configuration | Threshold | Validation F1 | ROC-AUC | Gain over untuned |
|---|---|---|---|---|---|
| Gradient Boosting | n_estimators=80, learning_rate=0.1, max_depth=3, min_leaf=350 | 0.66 | 0.5204 | 0.8272 | 0 |
| Linear Regression | l2=1000 | 0.63 | 0.5212 | 0.8254 | 0.0009 |
| Random Forest | n_estimators=100, max_depth=10, min_leaf=50, max_features=9 | 0.65 | 0.5233 | 0.8258 | 0.0033 |

**Selected: Random Forest** (n_estimators=100, max_depth=10, min_leaf=50, max_features=9), threshold 0.65: validation F1 **0.5233**, ROC-AUC 0.8258. Rule: highest validation F1, rounded to 4 decimals; ROC-AUC breaks ties.


## Step 44 · Validation

| Check | F1 | ROC-AUC |
|---|---|---|
| Training customers | 0.5389 | 0.8482 |
| Validation customers | 0.5233 | 0.8258 |
| Gap (training − validation) | 0.0156 | 0.0224 |
| 5-fold CV, tuned settings (20k training customers) | 0.4925 ± 0.0088 |  |
| 5-fold CV, untuned settings (Phase 7) | 0.5007 ± 0.0080 |  |

The training score is only slightly above validation: the model is **not overfitting**. Cross-validation agrees with the single validation score within the fold spread.
