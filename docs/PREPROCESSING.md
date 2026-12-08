# Mandatory Dataset Preparation Workflow

Dataset preparation is a required part of SAFWA.

## 1. Preserve raw data

Never modify the original raw download. Store it under `ml/datasets/raw/` and document its source.

## 2. EDA

Profile:
- shape
- data types
- distributions
- missing values
- duplicates
- category cardinality
- target distribution
- suspicious values
- correlations where appropriate

## 3. Cleaning

Handle only issues supported by evidence:
- missing values
- duplicate records
- invalid categories
- impossible numerical values
- inconsistent units/formats

Do not automatically delete every outlier. Investigate first.

## 4. Feature processing

Depending on the model:
- encode categorical values
- scale numerical features where appropriate
- create meaningful derived features
- remove leakage and identifiers that should not be predictive

Tree models generally do not require feature scaling.

## 5. Split before fitting preprocessing

For standard supervised learning:
- training set
- validation set
- test set

Fit imputers, encoders, scalers, and feature selectors using training data only. Then transform validation/test data using the fitted objects.

For time-dependent demand forecasting, use chronological/time-aware validation instead of random splitting.

## 6. Reproducibility

Save:
- preprocessing configuration
- feature list
- target definition
- random seed
- model hyperparameters
- fitted preprocessing pipeline
- trained model
- evaluation metrics

## 7. Final artifact

Each model should have a reproducible path from:
`raw -> cleaned -> processed -> train -> evaluate -> saved model -> API inference`.
