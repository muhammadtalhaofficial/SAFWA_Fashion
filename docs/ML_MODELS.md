# ML Models and Responsibilities

## Model 01 — Logistic Regression
Primary use: binary classification such as purchase likelihood, where a suitable labeled interaction target exists.

Typical metrics: ROC-AUC, PR-AUC, accuracy, precision, recall, F1, log loss, calibration.

## Model 02 — Linear Regression
Primary use: continuous sales/demand or other numerical target where the source data supports it.

Typical metrics: MAE, RMSE, R². For demand forecasting, use time-aware validation.

## Model 03 — SVM
Primary use: clothing fit classification or another supported binary/multiclass fashion target.

Typical metrics: accuracy, precision, recall, F1, confusion matrix.

## Model 04 — Gradient Descent
Primary use: explicit optimization of linear/logistic objectives.

Deliverables:
- objective/loss definition
- gradient calculation
- learning rate
- convergence/stopping rule
- training history
- evaluation against a baseline

## Model 05 — KNN
Primary use: product similarity/recommendation using engineered product/customer feature vectors.

Do not describe raw tabular KNN as image understanding. If image embeddings are later used, document that as a separate computer-vision pipeline.

## Model 06 — Decision Tree
Primary use: interpretable size/fit classification where the dataset supports the target.

Include tree depth/regularization and explainability considerations.

## Model 07 — Random Forest
Primary use: robust fit/purchase classification or supported structured fashion prediction.

Compare against Decision Tree and simpler baselines.

## Model 08 — Boosting
Primary use: fit, purchase, or numerical demand prediction depending on the chosen dataset and target.

Select a boosting implementation appropriate for the data and document hyperparameters.

## Model selection rule

Do not force every model onto the same task. A model is used only where the dataset, target type, feature representation, and evaluation method are appropriate.
