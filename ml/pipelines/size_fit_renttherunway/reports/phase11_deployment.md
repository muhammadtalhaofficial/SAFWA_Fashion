# RentTheRunway clothing fit · Phase 11: Model Saving & Deployment

Script: [`phase11_deployment.py`](../phase11_deployment.py). Generated 2026-12-07 23:22 UTC.


## Step 50 · Model Serialization

The model chosen in Phase 9 is written with **pickle** (Python's standard serializer; joblib is not available on this machine), read back, and the reloaded copy is run on the whole test set.

| Item | Value |
|---|---|
| File | artifacts/best_model.pkl |
| Algorithm | Gradient Boosting |
| Size | 0.14 MB |
| SHA-256 | 70ddabc53d4fcebc… |
| Reloaded copy gives identical probabilities on all test rows | yes |


## Step 51 · Preprocessing Pipeline Saving

A model is useless without the exact preprocessing it was trained on. Everything learned in Phases 3 and 4 is saved next to it as JSON (`preprocessing.json`): readable, and what the backend loads:

| Saved item | What it is | Learned in |
|---|---|---|
| label_maps | spelling merges, e.g. 'pants' → 'pant', 'd+' → 'dd' | Phase 3, step 15 |
| size_stats | average weight, BMI, bust per size (for the deviation features) | Phase 4, step 19 |
| preprocessor.numeric | median (for imputing), mean and std (for scaling) of 14 numeric features | Phase 4, steps 20 and 22 |
| preprocessor.categorical | vocabulary of each one-hot column (top 25 + 'other') | Phase 4, step 21 |
| feature_order | the 70 model inputs in order | Phase 4 |

Rebuilding the test matrix from the raw test rows with the **reloaded** JSON gives the same matrix the model was tested on: **identical**.


## Step 52 · API Integration

The backend (FastAPI, `backend/app/services/fit_model.py`) serves the model saved in step 50. It loads three files:

| File | What the backend uses it for |
|---|---|
| artifacts/best_model.pkl | the fitted Gradient Boosting, its decision weights and class names |
| artifacts/preprocessing.json | the same scaling, one-hot columns, size stats and spelling merges as training |
| artifacts/comparison.json | test metrics of all eight algorithms (admin console) and the active model's scores, shown under the Size Advisor's answer |

`comparison.json` marks **Gradient Boosting** (`gradient_boosting`) as the active model. Rerunning the pipeline replaces the three files; the API reads them again on restart, whichever algorithm wins.

**In-process test.** The backend module `fit_model` is imported and called with the *raw* fields of all 26,884 test rentals (it does its own feature engineering and scaling). Its probabilities are compared with the pipeline's:

| Test row | Pipeline P(s / f / l) | Backend P(s / f / l) | Backend says |
|---|---|---|---|
| 1 | 0.077 / 0.598 / 0.325 | 0.077 / 0.598 / 0.325 | fit |
| 2 | 0.206 / 0.527 / 0.267 | 0.206 / 0.527 / 0.267 | fit |
| 3 | 0.141 / 0.485 / 0.374 | 0.141 / 0.485 / 0.374 | fit |
| 4 | 0.275 / 0.501 / 0.224 | 0.275 / 0.501 / 0.224 | fit |
| 5 | 0.397 / 0.341 / 0.263 | 0.397 / 0.341 / 0.263 | small |

Same predicted class on **26,884/26,884** rows; largest probability difference **0.0000** (the API rounds to 4 decimals).

**HTTP test.** `POST /api/ai/fit-predict` on the running server answered `fit` with model `Gradient Boosting`. (A server started before this phase keeps the old files cached until it restarts.)


## Step 53 · Frontend Integration

| Where | File | What it shows |
|---|---|---|
| Product page → Size Advisor | src/components/SizeAdvisorModal.tsx → predictFit() in src/api/safwa.ts | P(small / fit / large) for the shopper's body and the chosen size, from POST /api/ai/fit-predict |
| Admin → Overview | src/admin/AdminOverview.tsx (ModelComparisonCard) | all eight algorithms and the baseline on the test set, from GET /api/ai/model-comparison |
| Admin → Models | src/admin/AdminModels.tsx | which model is live and its test scores |

The browser never sees the model: it sends the shopper's answers to the API and shows the reply. If the API is down, `predictFit()` returns null and the Size Advisor falls back to the size chart instead of showing a made-up number.


## Step 54 · Real-World Input Testing

Real shoppers type in capitals, skip fields and pick things the training data never had. Each case goes through the deployed service code:

| Input | Prediction | P(s / f / l) | Result |
|---|---|---|---|
| Typical shopper | large | 0.16 / 0.42 / 0.42 | ok |
| Upper-case, plural category ('Pants') | large | 0.08 / 0.35 / 0.57 | ok |
| Cup written 'D+' (merged to 'dd') | large | 0.15 / 0.39 / 0.46 | ok |
| Weight left blank | fit | 0.18 / 0.42 / 0.40 | ok |
| Only height and size | fit | 0.14 / 0.50 / 0.36 | ok |
| Category never seen in training | large | 0.10 / 0.44 / 0.46 | ok |
| Size far too small for the body | large | 0.04 / 0.20 / 0.75 | ok |
| Size far too large for the body | small | 0.57 / 0.26 / 0.17 | ok |

No input made the service fail: missing numbers fall back to the training median, unknown categories to the 'other' column, and the spelling merges from Phase 3 are applied to the input. Extreme sizes give confident 'small' / 'large' answers, the sensible direction.


## Step 55 · Monitoring

After launch the model can silently get worse if the shoppers change (new markets, a new size range). The training distribution of each key input is saved to `artifacts/monitoring_reference.json` (10 quantile bins). New traffic is compared with it using the **Population Stability Index**: PSI = Σ (new% − train%) × ln(new% / train%). Below 0.1 is stable, 0.1 to 0.25 worth watching, above 0.25 means retrain.

| Feature | PSI: test set vs training | PSI: simulated drift (+12%) | Simulated status |
|---|---|---|---|
| weight_lbs | 0.0003 | 0.8626 | act |
| height_in | 0.0004 | 7.024 | act |
| age | 0.0005 | 0.5027 | act |
| size | 0.0004 | 0.2895 | act |
| bust_band | 0.0002 | 5.136 | act |
| bmi | 0.0004 | 0.9125 | act |

The real test set shows no drift (it is the same population). Inflating every value by 12% (for example shoppers entering kilograms in a pounds field, or a new customer group) is caught.

- **Watch the score:** sample delivered rentals with returned fit feedback each month; alert if macro F1 falls below 0.4069 (test score 0.4369 minus 0.03).
- **Watch the inputs:** PSI per feature weekly, thresholds above.
- **Watch the outputs:** the share of 'small' / 'large' predictions against the training shares (small 14.0%, fit 72.7%, large 13.3%).
- **Retrain:** rerun phases 1 to 11 on the extended data; the backend picks up the new files on restart. The old `artifacts/` folder is kept in git history, so a bad release can be rolled back.
