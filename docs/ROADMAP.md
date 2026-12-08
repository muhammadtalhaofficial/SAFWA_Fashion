# Roadmap

## Phase 1 — SAFWA university ML project  ✅ complete

All thirteen steps are done; SAFWA is built, trained, served and documented.

1. ✅ Storefront experience built (Home, Shop, Product, Try Virtually, admin console) — replaces the original one-page studio.
2. ✅ Database schema + product/inventory catalogue in place (SQLite in `backend/app/data/`, `src/data/`).
3. ✅ Datasets selected and licensed/documented (`docs/DATASETS.md`): RentTheRunway clothing-fit (fit) and H&M Personalized Fashion Recommendations (demand).
4. ✅ Datasets downloaded (clothing-fit; H&M `transactions_train.csv`, 3.5 GB).
5. ✅ EDA / column inspection done per dataset.
6. ✅ Cleaning + preprocessing implemented (NumPy + stdlib only — compiled ML DLLs are blocked by Application Control).
7. ✅ All eight ML techniques implemented from scratch (`ml/common/np_ml.py`).
8. ✅ Models evaluated and the strongest selected by macro-F1 — **Gradient Boosting active (macro-F1 0.437)**.
9. ✅ Preprocessing stats + model artifacts saved per technique (`ml/*/artifacts/`).
10. ✅ FastAPI prediction endpoints added (`backend/app/main.py`, port 8001).
11. ✅ Frontend AI panels connected to the real endpoints (Size Advisor, admin Overview/Forecast), each tagged `model` or `heuristic`.
12. ✅ Inventory-aware filtering in recommendations and the admin Rules/Inventory pages.
13. ✅ Tested end-to-end, documented (`README.md`, `ml/README.md`, `docs/`), and presented (report + deck).

**Live ML today:** six from-scratch fit classifiers (active: Gradient Boosting) on RentTheRunway
clothing-fit, and a from-scratch Linear Regression demand model on H&M weekly transactions
(R² 0.31, log-units, time-aware validation; 0.18 one-step rolling-origin CV). Always named per `docs/DATASETS.md`.

## Phase 2 — Advanced AI / Virtual Try-On  (not started)

After the ML project (complete) and once time/compute allow. The Try Virtually page and the
`/api/ai/try-on` endpoint exist as an isolated, clearly-labelled slot (`model_not_connected`) so
the vision pipeline can be added without redesigning the store:
- image quality validation
- person detection
- pose analysis
- garment processing
- virtual try-on model integration
- output validation
- GPU/cloud execution strategy

## Phase 3 — Commercialization  (not started)

Only after validating the university project:
- production hosting
- managed database/storage
- payment integration
- privacy/legal review
- model monitoring
- scalable inference
- analytics
- commercial data/license review
