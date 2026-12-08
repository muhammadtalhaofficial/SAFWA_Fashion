# ML Serving Flows

How each trained model and engine travels from a UI action to a labeled result.
Every served result carries `source: "model" | "heuristic"` (or `trained: true/false`)
so a reader always knows whether a trained artifact or a transparent fallback produced
it. File references use `path:line` against the current tree.

Backend: FastAPI, NumPy-only inference (no scikit-learn/pandas — see the NumPy-only
constraint in the project README). Frontend: Vite + React 19. Every artifact is a JSON or
pickle file written by the `ml/` training scripts and loaded at request time.

---

## 1. Shared fit feature pipeline

The same ~75-dimension feature row is built in **two** places that must stay identical:

- **Training** — `ml/common/fit_data.py:clean()` (`ml/common/fit_data.py:137`)
- **Inference** — `_engineer()` in `backend/app/services/fit_model.py`, which imports the cleaning's own
  plausible ranges (`BOUNDS`), cup order and deviation list from `ml/common/fit_data.py`

Feature groups:

| Group | Features |
|-------|----------|
| Body | `weight_lbs`, `height_in`, `bmi` (703·w/h²), `age`, `size`, `bust_band` |
| Interactions | `size_sq`, `size_x_weight`, `size_x_bmi`, `size_x_bust` |
| Bust from ordinal cup | `cup_num` (A=1…J=10), `bust_vol` = band×cup, `size_x_cup` |
| Per-size deviations | `dev_weight_lbs`, `dev_bmi`, `dev_bust_band`, `dev_cup_num` |
| Categoricals (one-hot) | `body_type`, `category`, `rented_for`, `bust_cup` |

**Per-size deviations** directly encode body-vs-size mismatch — the core fit signal:

- `fit_size_stats(rows, train_idx)` in `ml/common/fit_data.py` computes, **on the train
  split only**, the mean of each base metric *for each size* →
  `{metric: {size_str: mean}, "_global": {metric: mean}}`.
- `apply_deviations()` in `ml/common/fit_data.py` fills `dev_<metric> = value − typical-for-its-size`.
- At inference, `preprocessing.json` carries that `size_stats`, and `_engineer()` rebuilds
  the deviations identically, falling back to the `_global` mean for an unseen size.

**Transform** — `_transform()` in `fit_model.py` applies the saved
preprocessor: numerics are median-imputed then z-scored `(v − mean)/std`; categoricals
are one-hot against the stored top-k vocab, with missing/unknown routed to an `OTHER` bucket.
Column order is fixed by the saved `numeric_order` / `categorical_order`.

**Leakage safety.** Preprocessor stats *and* `size_stats` are fit on the training split only,
saved in `preprocessing.json`, and reapplied verbatim at inference — so a served prediction is
built exactly as training built it, and no test/population information leaks in. The
cross-validation harness refits both per fold.

---

## 2. Fit classification — one served model, chosen by the pipeline

`backend/app/services/fit_model.py` serves whichever algorithm the size-fit pipeline selected
(Phase 9, on validation macro F1; currently **Gradient Boosting, test macro F1 0.437**). It loads
three files from `ml/pipelines/size_fit_renttherunway/artifacts/`, written by Phase 11:

| File | Holds |
|---|---|
| `best_model.pkl` | the fitted model, its decision weights and the class names |
| `preprocessing.json` | medians, means, stds, one-hot vocabularies, `size_stats`, spelling merges |
| `comparison.json` | test metrics of all eight algorithms and the baseline, and `active_model` |

`predict()` runs `_engineer` → `_transform` → the saved model's `predict_proba` →
`apply_decision_weights()`, which multiplies the probabilities by the validation-tuned
per-class weights and renormalises, so the displayed probabilities agree with the label. The
label is picked before rounding, exactly as the pipeline picks it.

Phase 11 calls this service in-process on **all 26,884 test rentals** and stops if any
prediction differs from the pipeline's. Retraining a different winning algorithm needs **no
code change**: Phase 11 rewrites the three files and the API reads them on restart.

**Endpoints** (`backend/app/main.py`):
`POST /api/ai/fit-predict` → `fit_model.predict()` ·
`GET /api/ai/model-comparison` (full metrics table).

---

## 3. Size Advisor flow (`src/components/SizeAdvisorModal.tsx`)

Two **separate** engines, two **separate** inputs, both results labeled by source.

1. **Input step** (`SizeAdvisorModal.tsx:201`) — body measurements (chest/waist/hips, cm) feed
   the size-chart engine; a profile (height, weight, body type) feeds the trained classifier.
   Both persist to `localStorage`.
2. **`compute()`** (`SizeAdvisorModal.tsx:124`) fires two backend calls:
   - **① Size recommendation** — `recommendSize()` → `POST /api/ai/size-recommendation` →
     `ai.size_recommendation()` (`backend/app/services/ai.py:64`). Scores each size-chart row by
     normalized distance of your measurements to the row midpoints, picks the best in-stock size
     + an alternative, returns per-measurement `lines` (tight/perfect/loose) and a confidence.
     Labeled `method: "size-chart baseline"`, `trained: false`. If the backend is offline, the
     frontend uses `heuristicSize()` on-device (`source: "heuristic"`).
   - **② Trained fit prediction** — `predictFit()` → `POST /api/ai/fit-predict` →
     `fit_model.predict()`. Returns P(small/fit/large) for the body + recommended size.
3. **Result step** (`SizeAdvisorModal.tsx:334`) — recommended size, a source badge (Live·API vs
   On-device + % match), a torso `BodyViz` colored by fit status, an in-stock size selector, and
   the `TrainedFitPanel` (`SizeAdvisorModal.tsx:472`) with the three probability bars — shown
   only when the model responds (`trained: true`).

---

## 4. Color / outfit matching ("complete the look")

- **UI** — the Product page (`src/pages/Product.tsx:54`) calls `matchColors(product.id, mode)`
  on a `ColorMode` toggle (`'matching' | 'contrast' | 'best'`).
- **Router** — `matchColors()` (`src/api/safwa.ts:319`): if admin-added products exist, compute
  client-side over the merged catalogue (so new garments participate); else
  `POST /api/ai/color-match`, falling back to `heuristicColors()` on an empty/unknown result.
- **Engine** — `ai.color_matches()` (`backend/app/services/ai.py:141`) scores each in-stock
  candidate and returns the 4 lowest:
  - **Color-family distance** (`_FAMILY_DISTANCE`) used per mode: `matching` = +dist (most
    tonal), `contrast` = −dist (most contrasting), `best` = `abs(dist − 1)` (balanced).
  - **Garment-role pairing** — `_role()` maps categories to bottom/top/layer/accessory
    (`_CATEGORY_ROLE`); a candidate complementary to the base role (`_COMPLEMENT`) gets 0,
    otherwise a +4 penalty. So picking trousers (a *bottom*) surfaces tops/layers, not other
    trousers.
- Labeled `method: "colour + outfit pairing"`, `trained: false`. The frontend `heuristicColors()`
  (`src/api/safwa.ts:288`) mirrors the identical algorithm, so results match either way. This is
  an honest heuristic baseline — there is no trained artifact behind it.

---

## 5. Demand forecasting (trained log-units Linear Regression)

- **Artifact** — `ml/models/store_demand_forecast/train.py` fits a log-units trend + yearly-seasonality
  ridge model on 31.8M H&M transactions and writes `demand_lr.json`: `history` (weekly actual vs
  fitted), `forecast` (12 weeks of `predicted_units` + multiplicative `lower`/`upper` band), and
  `metrics` (R² **0.31** time-aware; **0.18** under one-step rolling-origin CV).
- **Loader** — `_load_demand()` (`backend/app/services/ai.py:24`) reads the artifact **fresh on
  every call**, so retraining is served without a backend restart.
- **Serving paths:**
  - **Overview** — `forecast()` (`backend/app/services/ai.py:258`) → `POST /api/ai/forecast`:
    catalogue $ KPIs + the last 12 weeks of model actual-vs-fitted, `trained: true` (fallback: a
    labeled synthetic seasonal baseline, `trained: false`).
  - **Forward forecast** — `forecast_future(horizon)` (`backend/app/services/ai.py:317`) →
    `POST /api/ai/forecast-future`: last 12 weeks actual + the next `horizon` weeks with the band,
    `projectedUnits`, a `confidence` derived from band width, and `r2` from the artifact.
    `projectedSalesUsd` is hard-set to `0` — *"model predicts units only — no fabricated $"*.
  - **Raw** — `GET /api/ai/demand-model` (`backend/app/main.py:155`) returns the artifact as-is.

### 5b. Stock planner (per product, from the per-category model)

SAFWA has no sales history per product, so no model is trained per product. The stock planner
(`backend/app/services/stock_planner.py`) applies the trained per-category model
(`ml/models/demand_by_category`, Gradient Boosting + seasonal naive on H&M weekly sales) to each product:

| Step | Formula | Example: trousers, 100 sold, 50 in stock |
|---|---|---|
| Category change | `forecast_next_4_weeks / units_last_4_weeks - 1` | Trousers: +20.1% |
| Predicted next month | sold last month × (1 + change) | 120 |
| Safety buffer | predicted × category test WAPE (the model's average miss) | 120 × 18.4% → 23 |
| Keep in stock | ceil(predicted + safety) | 143 |
| Order now | max(0, keep in stock − in stock) | 93 |

Status: *Will run out* (stock below the prediction), *Tight* (covers the prediction, not the
buffer), *Covered*. Sold last month defaults to the catalogue's demo sales (past year ÷ 12); the
admin can type real numbers in. Served by `GET /api/ai/stock-plan` (every product) and
`POST /api/ai/stock-plan` (`{productId, lastMonthUnits?, onHand?}`); shown on Admin → Forecast.

---

## What is trained vs. a transparent baseline

| Flow | Backing |
|------|---------|
| Fit classification / Size Advisor P(fit) | **Trained** — 6 from-scratch models, active by macro-F1 |
| Demand forecast chart + R² + band | **Trained** — log-units Linear Regression on H&M |
| Review sentiment / segments / sales / geography (admin analytics) | **Trained / real aggregation** — see `ml/` |
| Live store review sentiment | **Trained** text model; a neutral text takes the shopper's stars (`reviews_store.sentiment_for`) |
| Size recommendation (recommended size) | Deterministic size-chart engine (baseline) |
| Color / outfit matching (Colour Match, Complete the Look) | Colour-harmony rule in CIELAB (no trained model) |
| Stock planner (next month's stock per product) | **Trained** per-category model applied to the product's sales |
| Admin $ KPIs, sell-through | Catalogue-derived (labeled) |

When the backend is offline, the UI degrades to transparent on-device heuristics and labels them
as such — the store never breaks and never misrepresents a fallback as a trained model.
