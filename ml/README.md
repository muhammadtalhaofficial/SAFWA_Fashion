# SAFWA — Machine Learning Suite

This directory contains the eight required ML techniques, each **implemented from
scratch in NumPy**, trained and evaluated on real fashion datasets, and served to
the storefront/admin through the FastAPI backend.

> **Why from scratch?** This machine's Windows Application Control policy blocks
> the compiled DLLs of pandas, scikit-learn and matplotlib (NumPy is allowed). So
> every model, metric, preprocessing step and chart here is built on NumPy + the
> Python standard library. For a fundamentals-focused project this is a feature,
> not a workaround — nothing is a black box.

## How the work flows (read the folders in this order)

```
datasets/raw ─► data_cleaning ─► exploratory_data_analysis ─► pipelines (11 phases) ─► artifacts ─► backend ─► store / admin
                     │                                     └─► models / analytics ─────► artifacts ─► backend ─► admin
                     └─► datasets/cleaned
```

| Step | Folder | What happens there | Look at |
|---|---|---|---|
| 1. Data | [`datasets/`](datasets/) | `raw/` holds the original downloads, `cleaned/` the cleaned files (both large, not in git). `samples/` has the first rows of each cleaned file; `documentation/` describes each dataset | `datasets/documentation/` |
| 2. Cleaning | [`data_cleaning/`](data_cleaning/README.md) | One folder per dataset (`hm/`, `online_retail/`, `renttherunway/`): profile the raw data, apply cleaning rules, write the before-vs-after report | `data_cleaning/<dataset>/reports/*_BEFORE_AFTER.md` |
| 3. Exploration | [`exploratory_data_analysis/`](exploratory_data_analysis/README.md) | Charts and findings on the cleaned H&M data that shaped the models | `exploratory_data_analysis/reports/HM_EDA.md` |
| 4. Algorithms | [`common/`](common/) | `np_ml.py`: all 8 algorithms and the preprocessing (impute, scale, one-hot) written from scratch. `fit_data.py`: loads and cleans the RentTheRunway data | `common/np_ml.py` |
| 5. Pipelines | [`pipelines/`](pipelines/README.md) | The course's 11 phases and 55 steps, one file per phase, for three tasks: [`size_fit_renttherunway/`](pipelines/size_fit_renttherunway/), [`churn_hm/`](pipelines/churn_hm/), [`buy_again_online_retail/`](pipelines/buy_again_online_retail/). Phase 4 is preprocessing; Phase 11 saves the served model | `pipelines/<task>/reports/phase01…phase11` |
| 6. Other models | [`models/`](models/README.md) | Single-script trained models for the admin console: demand forecasts, RFM customer segments, recommendations, review sentiment | `models/<model>/reports/` |
| 7. Analytics | [`analytics/`](analytics/README.md) | Sales summaries (counting, not learning) for the admin console | `analytics/<name>/artifacts/` |

Every model folder ends in `artifacts/`: the saved model or results the backend reads. Change a script,
rerun it, restart the backend, and the store or admin console shows the new numbers.

`requirements.txt` lists NumPy only.

---

## 1. Datasets

| Dataset | Task | Rows | Target | Source |
|---|---|---|---|---|
| **RentTheRunway clothing-fit** | Fit classification; review sentiment | 192,544 → **179,247** (cleaned) | `fit` ∈ {small, fit, large}; review rating | UCSD McAuley Lab / Misra et al. 2018 (Kaggle mirror) |
| **H&M transactions** | Churn, demand forecasts, customer segments, recommendations | 31,788,324 → **28,728,083** purchase lines (cleaned) | buys again in 30 days (churn); weekly units (demand) | Kaggle H&M Personalized Fashion Recommendations |
| **UCI Online Retail II** | Buy again in 90 days; revenue by country (admin, £) | 1,067,371 → **1,021,272** (cleaned) | buys again in 90 days | UCI Machine Learning Repository |

Each dataset's source, licence, columns and uses: [`datasets/documentation/`](datasets/documentation/)
and [`docs/DATASETS.md`](../docs/DATASETS.md).

**Every dataset has a before-vs-after cleaning report** in
[`data_cleaning/`](data_cleaning/README.md) (one folder per dataset):

| Dataset | Report | Main problems found and how they were handled |
|---|---|---|
| H&M | [`HM_BEFORE_AFTER.md`](data_cleaning/hm/reports/HM_BEFORE_AFTER.md) | 1.84M missing values filled only where the meaning is known; 92,746 price outliers removed; repeated rows merged |
| RentTheRunway | [`RTR_BEFORE_AFTER.md`](data_cleaning/renttherunway/reports/RTR_BEFORE_AFTER.md) | weight missing in 16%, bust in 10%: parsed, implausible values cleared, then filled with the training split's median; 13,297 rows identical to another on every model input removed |
| Online Retail II | [`RETAIL_BEFORE_AFTER.md`](data_cleaning/online_retail/reports/RETAIL_BEFORE_AFTER.md) | 34,335 duplicate rows, 5,801 postage/fee/adjustment lines and 5,963 zero-price lines removed; returns kept so revenue is net; 22% guest lines kept in revenue |

- Fit file: `ml/datasets/raw/Clothing Fit Dataset for Size Recommendation/renttherunway_final_data.json/…`
- H&M files: `ml/datasets/raw/H&M Personalized Fashion Recommendations/` (`transactions_train.csv`, `articles.csv`, `customers.csv`; also accepted in `ml/datasets/raw/`)

**One dataset, many algorithms — by design.** In each 11-phase pipeline all eight
algorithms share the *same* data, split and features, so the head-to-head comparison is
valid: only the algorithm changes. Different *tasks* use different datasets (fit →
RentTheRunway; churn, demand, segments, recommendations → H&M; buy again → Online Retail II).

---

## 2. Clothing-fit data — EDA, cleaning, features

- **Target distribution (imbalanced):** fit 142,058 (74%) · small 25,779 (13%) · large 24,707 (13%).
- **Cleaning** ([`common/fit_data.py`](common/fit_data.py)): parse messy strings
  (`"137lbs"`, `"5' 8\""`, `"34d"`), bound implausible values → NaN (not row deletion),
  then drop rows that are identical to another row on every model input and the label
  (192,544 → 179,247). Only 189 of the 13,297 removed rows are exact duplicates; the rest
  are different rentals that look the same to the model, and keeping both copies would let
  one sit in training and the other in test. Remaining blanks are filled with the
  **training split's** median (numbers) or an `other / missing` bucket (categories).
  Full counts: [`data_cleaning/renttherunway/reports/RTR_BEFORE_AFTER.md`](data_cleaning/renttherunway/reports/RTR_BEFORE_AFTER.md).
- **Features (75 after encoding):**
  - Numeric: `weight_lbs`, `height_in`, `bmi`, `age`, `size`, `bust_band`, plus
    **interaction terms** `size²`, `size×weight`, `size×bmi`, `size×bust` (fit is
    driven by body/size *mismatch*, which linear models only see through products).
  - **Bust from ordinal cup:** `cup_num` (A=1…J=10), `bust_vol` = band × cup, `size×cup`.
  - **Per-size deviation features** `dev_weight`, `dev_bmi`, `dev_bust_band`, `dev_cup`:
    how far a body is from the *typical* body for the size it chose, using **train-only**
    per-size means (saved as `size_stats` in `artifacts/preprocessing.json` and reused
    unchanged at inference). A direct, leakage-safe encoding of body/size mismatch.
  - Categorical (one-hot, top-25): `body_type`, `category`, `rented_for`, `bust_cup`.
- **Leakage prevention:** `rating`, `review_text`/`review_summary`, `review_date`
  and `user_id`/`item_id` are **excluded** — the model decides fit from attributes
  available *at recommend time* only. Preprocessing (impute/scale/encode) is fit on
  the **training split only**.

### H&M data — profiling, cleaning, EDA (feeds the admin console)

The H&M files go through a numbered pipeline whose file names say what each step does:

| Step | File | Output |
|---|---|---|
| 1 · profile raw data (before) | [`data_cleaning/hm/step1_profile_raw.py`](data_cleaning/hm/step1_profile_raw.py) | [`data_cleaning/hm/reports/hm_01_raw_profile.json`](data_cleaning/hm/reports/hm_01_raw_profile.json) |
| 2 · clean (rules C1–C7, A1–A5, T1–T6) | [`data_cleaning/hm/step2_clean.py`](data_cleaning/hm/step2_clean.py) | clean CSVs + [`data_cleaning/hm/reports/hm_02_cleaning_log.json`](data_cleaning/hm/reports/hm_02_cleaning_log.json) |
| 3 · before vs after report | [`data_cleaning/hm/step3_before_after_report.py`](data_cleaning/hm/step3_before_after_report.py) | **[`data_cleaning/hm/reports/HM_BEFORE_AFTER.md`](data_cleaning/hm/reports/HM_BEFORE_AFTER.md)** |
| EDA · charts + modelling notes | [`exploratory_data_analysis/hm_eda.py`](exploratory_data_analysis/hm_eda.py) | **[`exploratory_data_analysis/reports/HM_EDA.md`](exploratory_data_analysis/reports/HM_EDA.md)** |

Details and the full rule table: [`data_cleaning/README.md`](data_cleaning/README.md).

Models built on the clean H&M data:

| Model | Folder | Result (held-out test weeks) |
|---|---|---|
| Demand per category: Gradient Boosting + seasonal baseline, vs 4 baselines | [`models/demand_by_category/`](models/demand_by_category/README.md) | next-week error 16.0% vs 18.6% best baseline; 1-4 weeks 21.7% vs 20.3% |
| Customer segments: RFM K-Means, k chosen by silhouette and stability | [`models/customer_rfm_segments/`](models/customer_rfm_segments/README.md) | k = 4, silhouette 0.385; explains 17.4% of who buys next vs 16.0% for rule-based RFM scores |
| Recommendations: candidates + Gradient Boosting ranker, vs best sellers and rules | [`models/product_recommendations/`](models/product_recommendations/README.md) | MAP@12 0.0280 vs 0.0088 for last week's best sellers (3.2x) |
| Churn: will a customer buy again in 30 days (all 8 algorithms vs 2 baselines, 11 phases) | [`pipelines/churn_hm/`](pipelines/churn_hm/) | Random Forest, test F1 0.516 vs 0.499 for RFM scoring (ROC-AUC 0.828); later month ROC-AUC 0.820. Phase 11 scores all 1.36 M customers for the admin's contact list |

Per-customer features for the customer models come from
[`data_cleaning/hm/step4_customer_features.py`](data_cleaning/hm/step4_customer_features.py): features use only
purchases before 2020-08-24, and the 4 weeks after it are held out as the outcome.

---

## 3. Methodology (shared by all fit classifiers)

- **Split:** stratified 70 / 15 / 15 (train / val / test), `seed = 42`.
- **Class imbalance — two levers:**
  1. **Full inverse-frequency (`balanced`) sample weights** during training, so the
     minority *small* / *large* classes count as much as the majority *fit*.
  2. **Validation-tuned per-class decision weights.** After training, we grid-search a
     per-class multiplier `w` on the **validation split** to maximise macro-F1, and
     predict `argmax(proba · w)`. It is selected on validation and applied unchanged to
     test, so the lift is a real generalisation gain, not test-set fitting. At inference
     the backend multiplies the model's probabilities by `w` and renormalises, so the
     displayed probabilities stay consistent with the predicted label.
- **Metric for "active" model:** **macro-F1**. It is the robust, task-relevant measure
  for imbalanced multiclass and — unlike accuracy or cross-entropy — it is **not gamed by
  a model that just predicts the majority class** (see the SVM below).
- **Effect:** this recipe plus the engineered features (§5) lifted every model's macro-F1
  (the best went from **0.391 to about 0.44**), by trading away the "always predict *fit*"
  accuracy the majority baseline relies on in exchange for actually catching misfits.

---

## 4. The eight techniques

All eight are written from scratch in [`common/np_ml.py`](common/np_ml.py) and trained and compared
in every 11-phase pipeline ([`pipelines/`](pipelines/README.md), `pipelines/common/algorithms.py`).

| Technique | Where it is used |
|---|---|
| Linear Regression | Store-total demand forecast (`models/store_demand_forecast`); compared in every pipeline; selected for Online Retail |
| Logistic Regression | Compared in every pipeline (softmax for fit) |
| Gradient Descent | The optimizer behind Logistic Regression, SVM and Boosting; also compared as its own model |
| SVM (linear, hinge) | Compared in every pipeline |
| KNN | Compared in every pipeline |
| Decision Tree (CART) | Compared in every pipeline |
| Random Forest | Compared in every pipeline; selected for H&M churn |
| Gradient Boosting | Compared in every pipeline; **selected for size fit** (served in the store) |

---

## 5. Fit-classifier results (RentTheRunway pipeline, test set · 26,884 rentals)

From `pipelines/size_fit_renttherunway/artifacts/comparison.json` (Phase 10, test scored once):

| Model | Accuracy | Balanced acc | Macro-F1 | Weighted-F1 | ROC-AUC |
|---|---|---|---|---|---|
| Majority baseline | **0.727** | 0.333 | 0.281 | 0.612 | 0.500 |
| Linear Regression | 0.583 | 0.437 | 0.424 | 0.599 | 0.626 |
| Logistic Regression | 0.618 | 0.429 | 0.428 | 0.620 | 0.628 |
| Gradient Descent | 0.622 | 0.426 | 0.425 | 0.620 | 0.629 |
| SVM | 0.588 | 0.414 | 0.400 | 0.593 | 0.610 |
| KNN | 0.601 | 0.392 | 0.392 | 0.600 | 0.574 |
| Decision Tree | 0.604 | 0.425 | 0.422 | 0.610 | 0.620 |
| Random Forest | 0.619 | 0.431 | 0.430 | 0.620 | 0.633 |
| **Gradient Boosting (served)** | 0.609 | **0.443** | **0.437** | 0.616 | **0.642** |

### Honest findings
- **Fit prediction from coarse body data is hard and imbalanced.** The majority baseline "wins" raw
  accuracy (0.727) only by predicting *fit* for everyone. Every model trades some accuracy for catching
  misfits, which is what macro-F1 measures: all eight score 0.39–0.44 against the baseline's 0.28.
- **Gradient Boosting leads** macro-F1, balanced accuracy and ROC-AUC, and is the served model.
- **The ceiling is the data.** Most algorithms cluster near 0.43 because body attributes alone cannot
  explain fit; garment cut, fabric stretch and brand sizing are not recorded.

---

## 6. Demand forecasting — Linear Regression (store total)

This technique runs **live today on real H&M transactions**.
[`models/store_demand_forecast/train.py`](models/store_demand_forecast/train.py) streams the 3.5 GB
`transactions_train.csv` (stdlib `csv`, no pandas), aggregates **31,788,324 sales**
into **104 weekly units** buckets (2018-W39 → 2020-W38), and fits a **trend +
yearly-seasonality** linear model by closed-form ridge least squares, validated
**time-aware** (earlier 80% train, later 20% test — no leakage). The two sin/cos
harmonics capture the seasonal shape; the trend is linear in the parameters.

### Results (test · last 21 weeks)

| Metric | Value |
|---|---|
| R² (test) | **0.3089** |
| MAE | **47,140 units (±15.0%)** |
| RMSE | 66,602 units |
| Horizon | 12-week forecast + multiplicative 95% band |

Units are modelled on the **log scale** (demand is positive and right-skewed, so variance grows
with the level); predictions are exponentiated back to units and the band is multiplicative.

**Honest reading:** real retail sales are far less noisy than rental events, so the
H&M model explains **~31% of weekly variance** — a genuine signal, not just the mean —
while still tracking the level to within ~15%, with no future leakage.

**Run / retrain:**

```bash
backend/.venv/Scripts/python.exe ml/models/store_demand_forecast/train.py
```

It finds `transactions_train.csv` under
`ml/datasets/raw/H&M Personalized Fashion Recommendations/` (or `ml/datasets/raw/`),
caches the weekly series to `ml/datasets/cleaned/hm_demand_weekly.csv`, and writes
`models/store_demand_forecast/artifacts/demand_lr.json`. The admin → Forecast page serves
that artifact as the **"Trained demand model · Linear Regression"** card (R², MAE %,
trend, forecast chart), labelled with the dataset it was actually trained on.

## 7. Running the models

```bash
# Size fit, H&M churn and Online Retail: run the 11 phases in order
backend/.venv/Scripts/python.exe -I ml/pipelines/size_fit_renttherunway/phase01_collection_loading.py
...
backend/.venv/Scripts/python.exe -I ml/pipelines/size_fit_renttherunway/phase11_deployment.py

# Demand forecasting (H&M transactions_train.csv)
backend/.venv/Scripts/python.exe ml/models/store_demand_forecast/train.py
```

Phase 11 of each pipeline writes the served model to `pipelines/<dataset>/artifacts/`.

---

## 8. Backend integration

The FastAPI backend (`../backend/app`) loads the saved artifacts with NumPy only and serves:

| Endpoint | What it serves |
|---|---|
| `POST /api/ai/fit-predict` | The size-fit model Phase 9 selected: P(small / fit / large) |
| `GET /api/ai/model-comparison` | The size-fit test metrics; the admin card shows the served model vs its baseline |
| `GET /api/ai/hm-churn-pipeline` | H&M churn: test metrics, drivers, today's risk bands and contact list |
| `POST /api/ai/hm-churn-predict` | H&M churn probability for one customer |
| `GET /api/ai/retail-repeat-model` | Online Retail II buy-again model: metrics and at-risk customers |
| `GET /api/ai/demand-model` | The store-total Linear Regression demand forecast |
| `GET /api/ai/demand-by-category` | Per-category demand forecast vs baselines |
| `GET` / `POST /api/ai/stock-plan` | Stock planner: the per-category forecast applied to each product (next month's stock and units to order) |
| `GET /api/ai/customer-segments` | RFM K-Means segments |
| `GET /api/ai/recommendations-model` | Recommender, MAP@12 vs best sellers |
| `GET /api/ai/sentiment`, `POST /api/ai/sentiment-predict` | Review sentiment model and live scoring |
| `GET /api/ai/models-overview` | Every model on one page (see below) |

**Admin → Models** (`#/admin/models`) lists every model in one place: dataset, how it
was split, headline metric against its baseline, where it is used, and the paths of
its report and training script. Nothing on that page is typed in by hand:
[`backend/app/services/models_overview.py`](../backend/app/services/models_overview.py)
reads each model's saved artifact, so retraining a model updates the page. A model
whose artifact is missing shows as "not trained" with the script to run. Currently
7 of the 7 models with a baseline beat it on their headline metric. The H&M demand
forecast is the case to read in full: it wins one week ahead, but the seasonal
baseline is better 2 to 4 weeks ahead.

The storefront **Size Advisor** shows the active model's prediction with a
*"TRAINED MODEL"* badge; the **admin → Overview** shows the served fit model against its baseline;
the **admin → Forecast** shows the demand model. Every result is honestly labelled
(`trained: true`, model name, accuracy, and *"a baseline estimate, not a fit
guarantee"*).

---

*Models implemented from scratch (NumPy + stdlib). Datasets: RentTheRunway
clothing fit, H&M Personalized Fashion Recommendations and UCI Online Retail II. Check
each dataset's license / competition terms before redistribution or commercial use.*
