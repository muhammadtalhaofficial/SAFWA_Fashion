<p align="center"><img src="public/brand/safwa-logo.svg" alt="SAFWA" width="300" /></p>

# SAFWA — ML-First Fashion Store

A premium fashion storefront where the **machine learning is real and visible**. SAFWA
pairs a warm, editorial storefront with an admin console, and behind both runs a FastAPI
backend serving **eight ML techniques implemented from scratch in NumPy** (no
scikit-learn, no pandas), trained on real fashion datasets.

> **Why from scratch?** This machine's Windows Application Control policy blocks the
> compiled DLLs of pandas, scikit-learn and matplotlib (NumPy is allowed). Every model,
> metric, preprocessing step and chart is therefore built on NumPy + the Python standard
> library. For a fundamentals project that's a feature — nothing is a black box.

> **What has been done so far:** see [`docs/PROGRESS.md`](docs/PROGRESS.md), which lists every feature, model,
> score, decision and date in one place.

---

## What's in the box

| Side | Lives in | What it does |
|---|---|---|
| **Storefront** (customer) | `src/pages`, `src/components` | Home, Shop, Product detail, Size Advisor, **Try Virtually**, Cart |
| **Admin console** | `src/admin` | Sign-in gate → Overview, Forecast, ML Analytics, **Models**, Products, Inventory, Orders, Rules |
| **Backend API** | `backend/app` | FastAPI; serves AI size/fit, color-match, recommendations, forecasts, try-on |
| **ML suite** | `ml/` | 8 from-scratch techniques + training scripts + artifacts ([ml/README.md](ml/README.md)) |
| **Docs** | `docs/` | Architecture, datasets, preprocessing, model notes, roadmap |

The storefront and admin console both call the backend. When a trained model is available
the result carries a **live "TRAINED MODEL"** badge; when the backend is down the frontend
falls back to a transparent heuristic (`source: 'heuristic'`) so the UI never breaks.

---

## Tech stack

- **Frontend:** Vite 8 + React 19 + Tailwind CSS 4, `lucide-react` icons, a dependency-free
  hash router and React Context for cart + admin auth.
- **Design:** warm cream/ink palette (`#f4f1ea` / `#1a1714`, green accent `#6c9a7f`),
  Cormorant Garamond (serif display) + DM Sans.
- **Backend:** FastAPI (Python 3, pydantic v2), CORS open to localhost, NumPy-only inference.
- **ML:** NumPy + stdlib only (see the constraint above).

---

## Running it

### 1. Frontend
Prerequisite: Node.js.

```bash
npm install --legacy-peer-deps
npm run dev
```

Dev server runs at **http://localhost:3000**. Visit `#/admin` for the admin console
(demo credentials `admin` / `safwa2024`).

### 2. Backend (makes the badges go live)
Prerequisite: the Python venv at `backend/.venv` (NumPy installed).

```bash
backend/.venv/Scripts/python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8001
```

The frontend points at the backend via `.env.local` (`VITE_API_BASE`) with a runtime
`localStorage` override (`safwa.apiBase`). Port **8001** is used because 8000 is held by a
stale process on this machine.

### 3. Train / retrain the models
Each dataset has an 11-phase pipeline (one script per phase) in `ml/pipelines/`:

```bash
backend/.venv/Scripts/python.exe -I ml/pipelines/size_fit_renttherunway/phase01_collection_loading.py
# ... run phase02 to phase11 in order; Phase 11 saves the served model
```

See **[ml/pipelines/README.md](ml/pipelines/README.md)**.
Full ML write-up — datasets, methodology, results table, honest findings — is in
**[ml/README.md](ml/README.md)**.

---

## The eight ML techniques

Linear Regression, Logistic Regression, Gradient Descent, SVM, KNN, Decision Tree, Random Forest and
Gradient Boosting are written from scratch in `ml/common/np_ml.py`. Every 11-phase pipeline trains and
compares all eight against a simple baseline and keeps the best on validation:

| Pipeline | Served model | Test score | Baseline |
|---|---|---|---|
| RentTheRunway size fit | Gradient Boosting | macro-F1 0.437 | 0.281 |
| H&M churn | Random Forest | F1 0.516 | 0.499 |
| Online Retail II, buy again | Linear Regression | F1 0.720 | 0.639 |

Linear Regression also powers the store-total demand forecast (`ml/models/store_demand_forecast`).

---

## Datasets (always named — a project requirement)

| Dataset | Task | Source |
|---|---|---|
| **RentTheRunway clothing-fit** | Fit classification (`fit` ∈ small/fit/large) | UCSD McAuley Lab (Kaggle mirror) |
| **H&M transactions** | Demand forecasting (weekly units) | Kaggle H&M Personalized Fashion Recommendations |

- Fit data is in place under `ml/datasets/raw/Clothing Fit Dataset for Size Recommendation/`.
- **Demand is live now** on real H&M transactions (`ml/models/store_demand_forecast/train.py`):
  31.8 M sales streamed into 104 weekly buckets, log-units model, **R² 0.31, MAE 15.0 %** on a time-aware test (0.18 under one-step rolling-origin CV)
  split. The 3.5 GB `transactions_train.csv` lives under
  `ml/datasets/raw/H&M Personalized Fashion Recommendations/`. Download:
  <https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data>

Raw data is kept separate from cleaned/processed data. Check each dataset's license/terms
before redistribution or commercial use. See [docs/DATASETS.md](docs/DATASETS.md).

---

## Project structure

```text
SAFWA/
├── src/
│   ├── pages/        Home, Shop, Product, Checkout, Orders, Wishlist, SignIn, TryVirtually
│   ├── admin/        Overview, Forecast, Analytics, Models, Products, Inventory, Orders, Rules
│   ├── components/   Header, Footer, ProductCard, CartDrawer, SizeAdvisorModal, …
│   ├── api/safwa.ts  central API client (model | heuristic source on every call)
│   ├── data/         products, outfitters.json, rules
│   └── lib/          router, cart, formatters
├── backend/app/      FastAPI app + services (fit_model.py serves the size-fit pipeline's saved model)
├── ml/               8 techniques, 11-phase pipelines, artifacts, ml/README.md
├── docs/             architecture, datasets, preprocessing, roadmap
└── scripts/          import_outfitters.py (store catalogue)
```

---

## Status

- ✅ Storefront + Try Virtually + admin console (sign-in gated) built
- ✅ Real FastAPI backend with graceful heuristic fallback
- ✅ 8 algorithms compared on RentTheRunway; Gradient Boosting served (macro-F1 0.437)
- ✅ Linear Regression demand model trained & live on H&M transactions (R² 0.31; 0.18 one-step CV); RentTheRunway is the offline fallback

See [docs/IMPLEMENTATION_STATUS.md](docs/IMPLEMENTATION_STATUS.md) and
[docs/ROADMAP.md](docs/ROADMAP.md) for the fuller picture.

## Store catalogue source

The storefront catalogue (106 products: names, PKR prices, colours, sizes and
per-colour photos) is imported from the public Outfitters product feed
(outfitters.com.pk) by `scripts/import_outfitters.py`, which writes
`src/data/outfitters.json` and `backend/app/data/outfitters_catalog.json`.
Product data and imagery belong to Outfitters and are used here for academic
demonstration only. `unitsSold` / `onHand` are simulated, since stock and sales
figures are not public. The ML models are trained on the separate datasets
described above and are unaffected by the catalogue. Re-run the import with:

    backend\.venv\Scripts\python.exe -I scripts\import_outfitters.py
