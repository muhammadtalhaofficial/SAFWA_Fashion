# RentTheRunway clothing fit · Phase 4: Data Preprocessing

Script: [`phase04_preprocessing.py`](../phase04_preprocessing.py). Generated 2026-12-07 16:48 UTC.

Training rows used to learn every statistic below: 125,455 of 179,222 (the Phase 5 training split, seed 42).


## Step 19 · Categorical Encoding

**Ordinal encoding** for bust cup, because cups have a natural order (AA < A < B < ... < J):

| Cup | Number |
|---|---|
| aa | 0 |
| a | 1 |
| b | 2 |
| c | 3 |
| d | 4 |
| dd | 5 |
| e | 5 |
| ddd | 6 |
| f | 6 |
| dddd | 7 |
| g | 7 |
| h | 8 |
| i | 9 |
| j | 10 |

**One-hot encoding** for the other text columns: one 0/1 column per value. Only the 25 most common values in training get their own column; rare and blank values share an `other / missing` column, so an unseen value at prediction time never breaks the model.

| Column | Distinct values (train) | Own column | Into other / missing |
|---|---|---|---|
| body_type | 7 | 7 | 9,848 |
| category | 58 | 25 | 928 |
| rented_for | 8 | 8 | 6 |
| bust_cup | 12 | 12 | 12,256 |


## Step 20 · Feature Scaling

Each number is standardised, z = (x − mean) / std, after filling blanks with the median. Mean, std and median come from training rows only. Scaling matters for Logistic Regression, SVM, KNN and gradient descent (distance and step size depend on units); trees ignore it.

| Feature | Median (fills blanks) | Mean | Std |
|---|---|---|---|
| weight_lbs | 135 | 137.245 | 20.31 |
| height_in | 65 | 65.32 | 2.673 |
| bmi | 22.045 | 22.604 | 3.135 |
| age | 32 | 33.832 | 7.873 |
| size | 12 | 12.361 | 8.582 |
| bust_band | 34 | 34.188 | 1.668 |
| size_sq | 144 | 226.442 | 337.385 |
| size_x_bmi | 225.919 | 275.76 | 235.138 |
| bust_vol | 102 | 102.332 | 39.553 |
| size_x_cup | 32 | 38.855 | 35.129 |
| dev_weight_lbs | -0.6784 | -0.107 | 10.506 |
| dev_bmi | -0.1506 | -0.0241 | 1.874 |
| dev_bust_band | -0.0149 | -0.0015 | 1.245 |
| dev_cup_num | 0.0235 | 0.0023 | 1.06 |

After encoding and scaling each rental becomes a vector of **70 numbers**.


## Step 21 · Feature Transformation

| Feature | Skew | Skew after log | F-score | F-score after log |
|---|---|---|---|---|
| weight_lbs | 1.42 | 0.73 | 25 | 33.3 |
| bmi | 1.71 | 1.01 | 17.2 | 24.1 |
| size | 1.33 | -0.98 | 829 | 1,166 |

A log transform reduces skew but does not increase how well the feature separates the classes (F-score), and tree models are unaffected by any order-preserving transform. So no log transform is applied. The transformations that do help are the **square** of size (`size_sq`, a curved effect: misfit rises at both ends of the size range, see Phase 2) and the **ratio** BMI.


## Step 22 · Feature Selection

Rule (training rows only): drop a numeric feature if it does not separate the classes at all (ANOVA F < 1) or if it is almost a copy of a stronger feature (|r| > 0.97).

| Numeric feature | ANOVA F | Kept |
|---|---|---|
| dev_weight_lbs | 1,301 | yes |
| size | 829 | yes |
| dev_bmi | 786.7 | yes |
| size_x_bust | 688.6 | no |
| size_x_bmi | 448.1 | yes |
| size_x_weight | 439.9 | no |
| dev_bust_band | 392.8 | yes |
| size_x_cup | 385.1 | yes |
| size_sq | 339.5 | yes |
| dev_cup_num | 78.7 | yes |
| age | 25.4 | yes |
| weight_lbs | 25 | yes |
| bust_band | 19.2 | yes |
| bmi | 17.2 | yes |
| height_in | 13.6 | yes |
| bust_vol | 11 | yes |
| cup_num | 9.5 | no |

| Dropped | F | Reason |
|---|---|---|
| size_x_bust | 688.65 | near-copy of size (/r/ > 0.97) |
| size_x_weight | 439.94 | near-copy of size (/r/ > 0.97) |
| cup_num | 9.47 | near-copy of bust_vol (/r/ > 0.97) |

| Categorical feature | Cramér's V with fit | Kept |
|---|---|---|
| body_type | 0.02 | yes |
| category | 0.104 | yes |
| rented_for | 0.072 | yes |
| bust_cup | 0.014 | yes |

All four text columns are kept: their association is small but real, and one-hot columns cost little. Final input: 14 numeric + 4 categorical columns.

![feature scores](../charts/phase04_feature_scores.svg)


## Step 23 · Feature Engineering

*Runs before step 22: a feature has to exist before it can be selected.*

| New feature | Formula | Why |
|---|---|---|
| bmi | 703 × weight / height² | body shape in one number; weight alone mixes tall and heavy |
| bust_vol | bust band × cup number | bust volume, not just band |
| size_x_weight, size_x_bmi, size_x_bust, size_x_cup | size × measurement | fit depends on body and size together; linear models only see this through products |
| dev_weight_lbs, dev_bmi, dev_bust_band, dev_cup_num | measurement − average for the size chosen | how far this body is from the typical body that rents this size (averages from training rows only) |

Per-size averages were computed from 125,455 training rows for 56 sizes and are saved with the model, so a shopper's input is compared with the same averages.


## Step 24 · Class Imbalance Handling

| Class | Training rows | Share | Class weight |
|---|---|---|---|
| small | 17,570 | 14.0% | 2.38 |
| fit | 91,151 | 72.7% | 0.459 |
| large | 16,734 | 13.3% | 2.499 |

With 73% 'fit', a model that always answers 'fit' is 73% accurate and useless. Options considered: undersampling 'fit' (throws away data), oversampling the minorities (duplicates rows, slower, overfits trees), and **class weights**: each training error on 'small' or 'large' counts about 2.4× more. Class weights are used, plus per-class decision thresholds tuned on the validation set in Phase 7. Models are judged on macro F1, which treats the three classes equally.
