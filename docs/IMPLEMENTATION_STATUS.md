# Implementation Status

For the full record of everything done so far (features, models, scores, decisions, dates), see
[`PROGRESS.md`](PROGRESS.md).

The SAFWA ML work is complete: all eight techniques are implemented from scratch, trained on named
datasets, saved as artifacts, served by FastAPI, and connected to the frontend.

## Built and working

### Frontend
- SAFWA storefront: Home, Shop, Product detail, Try Virtually, and a cart (Vite + React 19 + Tailwind 4).
- Catalogue and product photos come from the public Outfitters product feed, imported by
  `scripts/import_outfitters.py` (UI and product data only; it is not used to train any model).
- AI Colour Match and Complete the Look rank colours with a transparent colour-harmony rule in
  CIELAB and show only in-stock pieces.
- Admin console (sign-in gated): Overview, Forecast, Inventory, Rules, and a **Models** page that
  lists every trained model with its test metric against a simple baseline.
- AI Size Advisor shows the trained fit model's P(small / fit / large) with a "trained model" badge.
- Admin Overview shows the served fit model vs its baseline; Forecast shows the trained demand model and
  a stock planner (next month's stock and units to order per product, from the per-category demand model).
- Every AI result is tagged `source: model` or `source: heuristic` so the UI never overstates what produced it.

### Backend
- FastAPI boundary (`backend/app`, port 8001), NumPy-only inference.
- Real inference: `/api/ai/fit-predict` (active fit model), `/api/ai/model-comparison`,
  `/api/ai/demand-model`, `/api/ai/forecast`, `/api/ai/forecast-future`, `/api/ai/stock-plan`,
  `/api/ai/hm-churn-pipeline`, `/api/ai/hm-churn-predict`, `/api/ai/retail-repeat-model`,
  `/api/ai/models-overview`.
- Colour Match endpoints (`/api/ai/colour-look`, `/api/ai/colour-suggest`) use the colour-harmony rule.
- Transparent heuristic fallbacks (size-chart, colour-family, catalogue velocity) are clearly
  labelled `trained: false` and only used when a trained artifact is absent.
- Virtual try-on (`/api/ai/try-on`) is an intentional Phase 2 slot — returns `model_not_connected`.

### ML
- Eight techniques implemented from scratch in NumPy + stdlib (`ml/common/np_ml.py`); Gradient Descent is the shared optimizer.
- Eight algorithms compared on RentTheRunway clothing-fit (75 features, balanced weights,
  validation-tuned decision weights). Active model: **Gradient Boosting, macro-F1 0.437** (baseline 0.281).
- Demand: from-scratch Linear Regression on **H&M weekly transactions** — 31.8 M sales → 104 weeks,
  **R² 0.31, MAE 15.0%** (log-units, time-aware); **0.18** under one-step rolling-origin CV. RentTheRunway rental dates are an offline fallback.
- Real artifacts and metrics saved per technique (`ml/*/artifacts/`); no fabricated scores or predictions.
- **11-phase pipelines** (`ml/pipelines/`, see its README): each dataset runs the course's 55 steps,
  one script and one report per phase, with all eight algorithms compared and the test set scored once.

  | Dataset | Task | Selected model | Test score | Baseline |
  |---|---|---|---|---|
  | RentTheRunway | Fit: small / fit / large | Gradient Boosting | macro-F1 0.437 | 0.281 (majority class) |
  | H&M | Churn: buys again in 30 days? | Random Forest | F1 0.516, ROC-AUC 0.828 | F1 0.499 (RFM score) |
  | Online Retail II | Buys again in 90 days? | Linear Regression | F1 0.720, ROC-AUC 0.818 | F1 0.639 (bought in last 90 days) |

### Documentation
- `README.md`, `ml/README.md`, and `docs/` (project scope, datasets, preprocessing, ML responsibilities,
  architecture, roadmap, project structure), plus a written report and a presentation deck.

## Remaining / optional (non-blocking)

1. Phase 2 Virtual Try-On vision pipeline (isolated slot already in place).
2. Optional: back the colour-match / size-chart baselines with trained models
   (currently honest rules) per the per-model responsibilities in `docs/ML_MODELS.md`.
3. Optional hardening: cross-validation instead of a single split; richer garment-level features
   (cut, fabric, brand sizing) to push past the observed fit-data ceiling (~0.43 macro-F1).
