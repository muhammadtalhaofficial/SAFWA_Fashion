# RentTheRunway clothing fit · Phase 10: Final Testing

Script: [`phase10_final_testing.py`](../phase10_final_testing.py). Generated 2026-12-07 18:01 UTC.


## Step 45 · Load Best Model

| Item | Value |
|---|---|
| File | work/tuned.pkl (written by Phase 9) |
| SHA-256 | ee5ad8fbb2c544dc… |
| Algorithm | Gradient Boosting |
| Hyperparameters | n_estimators=100, learning_rate=0.3, max_depth=3, min_leaf=150 |
| Decision weights (small, fit, large) | 0.6, 1.0, 0.7 |
| Validation macro F1 when selected | 0.4403 |


## Step 46 · Unseen Data Testing

The test set (26,884 rentals) was set aside in Phase 5 and not used for training, tuning, thresholds or model choice. It is scored **once**, here.

| Metric | Test | Validation (Phase 9) |
|---|---|---|
| Accuracy | 0.6088 | — |
| Precision (macro) | 0.4347 | — |
| Recall (macro) | 0.4427 | — |
| F1 (macro) | 0.4369 | 0.4403 |
| F1 (weighted) | 0.6163 | — |
| ROC-AUC (one vs rest) | 0.6423 | — |
| Log loss | 1.045 | — |
| Brier score (MSE of probabilities) | 0.2161 | — |

| Class | Precision | Recall | F1 | Rentals |
|---|---|---|---|---|
| small | 0.2988 | 0.2834 | 0.2909 | 3,765 |
| fit | 0.7584 | 0.7244 | 0.741 | 19,533 |
| large | 0.2468 | 0.3204 | 0.2788 | 3,586 |

![test confusion matrix](../charts/phase10_confusion_test.svg)

For the record, all eight models on the same test set (the choice was already made on validation):

| Algorithm | Test macro F1 | Test accuracy | Test ROC-AUC |
|---|---|---|---|
| Gradient Boosting | 0.4369 | 0.6088 | 0.6423 |
| Random Forest | 0.4298 | 0.6191 | 0.6326 |
| Logistic Regression | 0.4279 | 0.6182 | 0.6284 |
| Gradient Descent | 0.4253 | 0.6217 | 0.6293 |
| Linear Regression | 0.4243 | 0.5831 | 0.6257 |
| Decision Tree | 0.4216 | 0.6039 | 0.6204 |
| SVM | 0.3998 | 0.5882 | 0.6098 |
| KNN | 0.3919 | 0.6012 | 0.5743 |
| baseline | 0.2805 | 0.7266 | 0.5 |


## Step 47 · Prediction Testing

Twelve test rentals with the model's probabilities (small / fit / large):

| Weight | Height | Size | Category | Body type | P(s / f / l) | Predicted | Actual | Correct |
|---|---|---|---|---|---|---|---|---|
| 120 | 63 | 1 | gown | petite | 0.11 / 0.50 / 0.39 | fit | fit | True |
| 127 | 67 | 8 | dress | athletic | 0.27 / 0.42 / 0.30 | fit | small | False |
| — | 64 | 14 | romper | hourglass | 0.19 / 0.39 / 0.43 | fit | small | False |
| 145 | 69 | 14 | top | athletic | 0.36 / 0.39 / 0.25 | fit | fit | True |
| 125 | 61 | 14 | dress | petite | 0.48 / 0.25 / 0.27 | small | fit | False |
| 135 | 70 | 12 | dress | athletic | 0.48 / 0.35 / 0.17 | fit | fit | True |
| 155 | 67 | 12 | dress | athletic | 0.31 / 0.36 / 0.32 | fit | fit | True |
| 150 | 61 | 12 | dress | hourglass | 0.24 / 0.39 / 0.37 | fit | fit | True |
| — | 63 | 8 | dress | athletic | 0.31 / 0.36 / 0.33 | fit | large | False |
| 110 | 62 | 8 | gown | athletic | 0.42 / 0.43 / 0.16 | fit | fit | True |
| 250 | 65 | 57 | dress | hourglass | 0.47 / 0.31 / 0.22 | fit | fit | True |
| 127 | 70 | 5 | gown | straight & narrow | 0.22 / 0.45 / 0.32 | fit | fit | True |

**Behaviour check.** The same shopper (135 lb, 5'5", 34C, hourglass, party dress) trying different sizes. A sensible model says 'small' for sizes below her own and 'large' above it:

| Size | P(small) | P(fit) | P(large) | Prediction |
|---|---|---|---|---|
| 2 | 0.073 | 0.18 | 0.747 | large |
| 4 | 0.084 | 0.162 | 0.755 | large |
| 8 | 0.201 | 0.328 | 0.471 | large |
| 12 | 0.413 | 0.328 | 0.26 | fit |
| 16 | 0.636 | 0.209 | 0.155 | small |
| 20 | 0.704 | 0.161 | 0.135 | small |
| 24 | 0.703 | 0.161 | 0.137 | small |

P(large) rises and P(small) falls as the size goes up: **not monotonic, see below**.

![size sweep](../charts/phase10_size_sweep.svg)


## Step 48 · Error Analysis

| Error type | Rentals | Share of errors |
|---|---|---|
| actual fit, predicted large | 3,150 | 29.9% |
| actual small, predicted fit | 2,341 | 22.3% |
| actual fit, predicted small | 2,233 | 21.2% |
| actual large, predicted fit | 2,166 | 20.6% |
| actual small, predicted large | 357 | 3.4% |
| actual large, predicted small | 271 | 2.6% |

Opposite mistakes (small predicted as large or the reverse) are only 6.0% of errors; almost all errors are between 'fit' and one neighbour, the borderline cases a shopper would also find hard to call.

| Group (≥ 400 test rentals) | Rentals | Error rate |
|---|---|---|
| category: shift | 780 | 52.2% |
| category: top | 674 | 48.8% |
| body_type: apple | 687 | 45.3% |
| category: dress | 12,601 | 44.2% |
| category: romper | 444 | 43.2% |
| body_type: pear | 3,075 | 43.0% |
| body_type: full bust | 2,081 | 41.7% |
| body_type: hourglass | 7,794 | 39.6% |
| body_type: straight & narrow | 1,993 | 38.2% |
| body_type: petite | 3,078 | 37.8% |
| body_type: athletic | 6,116 | 37.4% |
| category: maxi | 514 | 36.4% |
| body_type: missing | 2,060 | 34.9% |
| category: jumpsuit | 765 | 34.0% |
| category: sheath | 2,771 | 32.6% |
| category: gown | 6,353 | 26.5% |

Most confident mistakes (the model was sure and wrong):

| Weight | Height | Size | Category | Predicted | Confidence | Actual |
|---|---|---|---|---|---|---|
| 145 | 63 | 8 | coat | large | 0.86 | small |
| 135 | 70 | 16 | mini | small | 0.86 | large |
| 145 | 63 | 4 | cardigan | large | 0.86 | fit |
| 140 | 64 | 20 | mini | small | 0.85 | large |
| 125 | 63 | 16 | dress | small | 0.85 | fit |

Typical causes: the same measurements and size recorded with opposite outcomes (fit is partly personal taste), and garments that run unusually small or large for their size.


## Step 49 · Generalization Testing

| Split | Macro F1 | Accuracy |
|---|---|---|
| Training | 0.4577 | 0.6212 |
| Validation | 0.4403 | 0.6113 |
| Test (new data) | 0.4369 | 0.6088 |

Test macro F1 is 0.003 below validation. A difference this small means the model generalises to new customers as expected and the validation-based choices did not overfit the validation set.

| Test subgroup | Rentals | Macro F1 |
|---|---|---|
| Weight given | 22,699 | 0.4437 |
| Weight missing (imputed) | 4,185 | 0.3737 |

Shoppers who leave weight blank get somewhat weaker predictions, as expected, but the model still works for them thanks to median imputation instead of failing.
