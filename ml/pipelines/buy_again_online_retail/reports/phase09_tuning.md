# Online Retail II customer repeat purchase · Phase 9: Hyperparameter Tuning

Script: [`phase09_tuning.py`](../phase09_tuning.py). Generated 2026-12-07 18:18 UTC.


## Step 41 · Hyperparameter Selection

| Algorithm | Search | Space |
|---|---|---|
| Linear Regression | grid | l2 ∈ [0.1, 1, 10, 100] |
| Gradient Descent | grid | lr ∈ [0.2, 0.5, 1.0]; iterations ∈ [300, 800] |
| KNN | grid | k ∈ [5, 15, 25, 45, 75] |


## Step 42 · Grid Search / Random Search

**Linear Regression** (grid search, 4 configurations; start 0.7112):

| Configuration | Threshold | Validation F1 |
|---|---|---|
| l2=0.1 | 0.48 | 0.7112 |
| l2=1 | 0.48 | 0.7112 |
| l2=10 | 0.48 | 0.7102 |
| l2=100 | 0.48 | 0.7102 |

**Gradient Descent** (grid search, 6 configurations; start 0.7087):

| Configuration | Threshold | Validation F1 |
|---|---|---|
| lr=0.5, l2=0.0001, iterations=800 | 0.46 | 0.7093 |
| lr=1.0, l2=0.0001, iterations=300 | 0.46 | 0.7093 |
| lr=1.0, l2=0.0001, iterations=800 | 0.46 | 0.7093 |
| lr=0.2, l2=0.0001, iterations=800 | 0.47 | 0.7087 |
| lr=0.5, l2=0.0001, iterations=300 | 0.47 | 0.7087 |
| lr=0.2, l2=0.0001, iterations=300 | 0.45 | 0.7082 |

**KNN** (grid search, 5 configurations; start 0.7066):

| Configuration | Threshold | Validation F1 |
|---|---|---|
| k=15, n_prototypes=3679 | 0.34 | 0.7168 |
| k=45, n_prototypes=3679 | 0.41 | 0.71 |
| k=75, n_prototypes=3679 | 0.42 | 0.7088 |
| k=25, n_prototypes=3679 | 0.36 | 0.7066 |
| k=5, n_prototypes=3679 | 0.34 | 0.6734 |


## Step 43 · Best Model Selection

| Algorithm | Configuration | Validation F1 | 5-fold CV F1 (mean ± std) |
|---|---|---|---|
| Linear Regression | l2=1.0 | 0.7112 | 0.6990 ± 0.0156 |
| Linear Regression | l2=0.1 | 0.7112 | 0.6988 ± 0.0158 |
| Gradient Descent | lr=0.5, l2=0.0001, iterations=400 | 0.7087 | 0.6984 ± 0.0165 |
| Gradient Descent | lr=0.5, l2=0.0001, iterations=800 | 0.7093 | 0.6967 ± 0.0159 |
| KNN | k=25, n_prototypes=3679 | 0.7066 | 0.6956 ± 0.0145 |
| KNN | k=15, n_prototypes=3679 | 0.7168 | 0.6845 ± 0.0116 |

With 788 validation customers, one customer more or less moves F1 by about 0.001, so the gaps between configurations on validation alone are mostly noise. The final choice therefore uses **5-fold cross-validation** over the 3,679 training customers (every customer is scored once), for each candidate's best tuned configuration and its starting configuration.

**Selected: Linear Regression** (l2=1.0), threshold 0.48: CV F1 **0.6990**, validation F1 0.7112.


## Step 44 · Validation

| Check | Value |
|---|---|
| Training F1 | 0.7013 |
| Validation F1 | 0.7112 |
| Gap | -0.01 |
| 5-fold CV F1 (tuned) | 0.6990 ± 0.0156 |
| 5-fold CV F1 (start) | 0.6990 ± 0.0156 |

Small train–validation gap: no serious overfitting.
