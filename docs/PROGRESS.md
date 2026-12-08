# SAFWA: everything done so far

This file records the whole project in one place: what was built, where it lives, which numbers are real and
which decisions were made. Read it first when coming back to the project.

Last updated: 2026-12-08.

---

## 1. The project in one paragraph

SAFWA is an online fashion store with a customer storefront and an admin console. It is graded as a
**machine-learning project**, so the AI features must be backed by models that were really trained. Every model is
written **from scratch in NumPy**, because this computer's Windows Application Control blocks pandas, scikit-learn,
joblib and matplotlib. Charts are SVG files and models are saved with `pickle` and JSON.

| Part | Folder | Technology |
|---|---|---|
| Storefront and admin console | `src/` | Vite + React 19 + Tailwind 4, port **3000** |
| Backend API | `backend/app/` | FastAPI, port **8001**, NumPy-only inference, SQLite stores |
| Machine learning | `ml/` | NumPy + Python standard library |
| Documentation | `docs/`, `README.md`, `ml/README.md`, `ml/pipelines/README.md` | Markdown |

---

## 2. Datasets: which one is used for what

| Dataset | Used for | Trained on? |
|---|---|---|
| **RentTheRunway clothing fit** (UCSD McAuley / Misra et al. 2018) | Size fit model, review sentiment | Yes |
| **H&M Personalized Fashion Recommendations** (Kaggle) | Demand forecasts, customer segments, recommendations, churn | Yes |
| **UCI Online Retail II** | "Will the customer buy again?" model, sales-by-country analytics | Yes |
| **Outfitters product feed** (outfitters.com.pk) | **Store UI only**: product names, prices, colours, photos | **No** |

**Decision about Outfitters (2026-12-07):** the Outfitters feed is used only to fill the store with real products and
photos (`scripts/import_outfitters.py` → `src/data/outfitters.json` and `backend/app/data/outfitters_catalog.json`).
A colour-pairing model had been trained on Outfitters photos (`ml/14_colour_pairing/` and an 11-phase pipeline
`ml/pipelines/outfitters/`). That was never asked for, so both were **removed**. AI Colour Match now uses the
transparent colour-harmony rule (section 4).

Raw and cleaned datasets (`ml/datasets/raw/`, `ml/datasets/cleaned/`) and pipeline work files (`ml/pipelines/*/work/`) are
large and **git-ignored**. They stay on this computer only.

---

## 3. Storefront (customer side)

| Feature | Where | Notes |
|---|---|---|
| Home page | `src/pages/Home.tsx` | Video hero, category tiles, product rails, menswear capsule |
| Shop | `src/pages/Shop.tsx` | Search, sort, filters, sale prices |
| Product page | `src/pages/Product.tsx` | Per-colour photos from every angle; the chosen colour carries over from the product card |
| Size guide | `src/components/SizeGuideModal.tsx` | Size charts |
| **AI Size Finder** | `src/components/SizeAdvisorModal.tsx` | Recommended size plus the trained fit model's P(small / fit / large) |
| **AI Colour Match** / Complete the Look | `src/components/ColourMatchModal.tsx` | Colour-harmony rule, only in-stock pieces |
| Reviews | `src/components/ProductReviews.tsx` | Each review says whether it is about the product or about shopping with SAFWA, and is scored live by the trained sentiment model |
| Try Virtually | `src/pages/TryVirtually.tsx` | Phase 2 slot; the API answers `model_not_connected` |
| Cart, checkout, orders | `CartDrawer.tsx`, `Checkout.tsx`, `Orders.tsx` | Mock checkout; orders saved on the server |
| Wishlist | `src/pages/Wishlist.tsx` | Kept between visits |
| Sign in | `src/pages/SignIn.tsx` | One sign-in page with Customer and Admin roles; real customer accounts with passwords |

Design: the whole UI was switched to a **black-and-white theme**. All prices are in **US dollars**.

---

## 4. Admin console

Signed-in admins only (local demo account `admin` / `safwa2024`; it is not a real password).

| Page | File | Shows |
|---|---|---|
| Overview | `src/admin/AdminOverview.tsx` | KPIs, trained demand chart, fit-model comparison |
| Forecast | `src/admin/AdminForecast.tsx`, `CategoryForecastPanel.tsx` | Store-total and per-category demand forecasts |
| ML Analytics | `src/admin/AdminAnalytics.tsx`, `ChurnPanel.tsx`, `RecommendationsPanel.tsx` | Sentiment, segments, sales, geography, churn, recommendations |
| **Models** | `src/admin/AdminModels.tsx` | Every trained model, its test score against a simple baseline |
| Products | `src/admin/AdminProducts.tsx` | Add, edit and bulk-edit products, multiple images, new categories |
| Inventory, Orders, Rules | `AdminInventory.tsx`, `AdminOrders.tsx`, `AdminRules.tsx` | Stock, orders, store rules |

**AI Colour Match** (`backend/app/services/colour_match.py`) scores how well two colours go together with a rule in
CIELAB colour space: neutrals go with everything, and lightness contrast, similar hues and complementary hues score
higher. The score is squashed to 0..1 and every result says `source: "rule"` and `trained: false`.

---

## 5. Trained models (what the admin Models page shows)

All numbers below are read from the saved artifacts by `backend/app/services/models_overview.py`; none are typed by
hand. Every score is on data the model never trained on.

| Model | Algorithm | Dataset | Metric | Score | Baseline | Code |
|---|---|---|---|---|---|---|
| H&M data cleaning | 18 cleaning rules | H&M | Purchase lines kept | 28,728,083 | 31,788,324 raw | `ml/data_cleaning/hm/step2_clean.py` |
| Demand per category | Gradient Boosting + seasonal naive | H&M weekly sales | WAPE (lower is better) | **16.0%** | 18.6% | `ml/models/demand_by_category/train.py` |
| Customer segments | K-Means, k = 4 | 1.34 M H&M customers | Variance of "bought again" explained | **17.4%** | 16.0% (RFM rules) | `ml/models/customer_rfm_segments/train.py` |
| Product recommendations | Gradient Boosting ranker | H&M purchases | MAP@12 | **0.0280** | 0.0088 (best sellers) | `ml/models/product_recommendations/train.py` |
| Churn prediction (11 phases) | Random Forest | 100,000 H&M customers | F1 | **0.516** | 0.499 (RFM score) | `ml/pipelines/churn_hm/` |
| Demand, store total | Linear Regression (trend + seasonality, log units) | H&M, 104 weeks | R² | **0.309** | none | `ml/models/store_demand_forecast/train.py` |
| Size fit (11 phases) | Gradient Boosting | RentTheRunway | Macro F1 | **0.437** | 0.281 (always "fit") | `ml/pipelines/size_fit_renttherunway/` |
| Review sentiment | Multinomial Naive Bayes (words, phrases, negation) | 192,460 RentTheRunway reviews | Macro F1 | **0.543** (one-line titles 0.546) | 0.320 (always positive) | `ml/models/review_sentiment/train.py` |
| Buy again in 90 days (11 phases) | Linear Regression | 5,256 Online Retail II customers | F1 | **0.720** | 0.639 (bought in last 90 days) | `ml/pipelines/buy_again_online_retail/` |

All 8 models that have a baseline beat it. The eight course algorithms (Linear Regression, Logistic Regression,
Gradient Descent, SVM, KNN, Decision Tree, Random Forest, Gradient Boosting) are written in
`ml/common/np_ml.py` and run through `ml/pipelines/common/algorithms.py`.

---

## 6. The 11-phase pipelines (the course sequence)

The teacher's sequence of 11 phases and 55 steps is followed for **three datasets**: RentTheRunway, H&M and
Online Retail II. Each phase is its own script with its own report:

```
ml/pipelines/<dataset>/phase01_collection_loading.py   → reports/phase01_collection_loading.md
ml/pipelines/<dataset>/phase02_eda.py                  → reports/phase02_eda.md
...
ml/pipelines/<dataset>/phase11_deployment.py           → reports/phase11_deployment.md
```

| Phase | Steps |
|---|---|
| 1. Data Collection & Loading | 1–5 |
| 2. Exploratory Data Analysis | 6–12 |
| 3. Data Cleaning | 13–18 |
| 4. Data Preprocessing | 19–24 |
| 5. Data Splitting (70/15/15) | 25–27 |
| 6. Model Selection | 28–30 |
| 7. Model Training | 31–36 |
| 8. Model Evaluation | 37–40 |
| 9. Hyperparameter Tuning | 41–44 |
| 10. Final Model Testing | 45–49 |
| 11. Model Saving & Deployment | 50–55 |

Rules every pipeline follows:

- The split is made before any statistic is learned, so no test information leaks into training.
- Thresholds, model choice and hyperparameters are chosen on validation (or cross-validation when validation is
  small). The test set is scored **once**, in Phase 10. H&M also has an out-of-time test month.
- Every model is compared with a simple baseline.
- Phase 11 saves the model to `artifacts/`, sends test rows through the backend API and checks that the answers match
  the pipeline exactly (RentTheRunway 200/200 rows, H&M difference 0.00005).

Helper files (not phases): `renttherunway/models.py`, `hm/hm_lib.py`, `online_retail/retail_lib.py`. Shared code:
`ml/pipelines/common/` (`report.py`, `eda.py`, `charts.py`, `metrics.py`, `algorithms.py`, `store.py`).

Run a pipeline from the project root folder:

```
backend/.venv/Scripts/python.exe -I ml/pipelines/<dataset>/phase01_collection_loading.py
```

Data cleaning for every dataset also has a before-vs-after report in `ml/data_cleaning/<dataset>/reports/`.

---

## 7. Backend API (main endpoints)

| Endpoint | Purpose |
|---|---|
| `POST /api/ai/fit-predict`, `GET /api/ai/model-comparison` | Size fit model |
| `POST /api/ai/forecast`, `POST /api/ai/forecast-future`, `GET /api/ai/demand-model`, `GET /api/ai/demand-by-category` | Demand |
| `GET /api/ai/stock-plan`, `POST /api/ai/stock-plan` | Stock planner: next month's stock per product |
| `GET /api/ai/customer-segments`, `GET /api/ai/recommendations-model` | H&M models |
| `GET /api/ai/hm-churn-pipeline`, `POST /api/ai/hm-churn-predict` | H&M churn model (11 phases); also feeds the ML Analytics churn panel |
| `GET /api/ai/retail-repeat-model` | Online Retail "buy again" model |
| `GET /api/ai/sentiment`, `POST /api/ai/sentiment-predict` | Review sentiment |
| `GET /api/ai/sales`, `/geography` | Admin analytics |
| `POST /api/ai/colour-look`, `/colour-suggest`, `/color-match` | Colour Match (rule) |
| `GET /api/ai/models-overview` | Everything on the admin Models page |
| `POST /api/ai/try-on` | Phase 2 slot (`model_not_connected`) |

Services are in `backend/app/services/`. Products, orders, reviews and customers are stored in SQLite files in
`backend/app/data/*.db` (created at runtime, not committed).

---

## 8. Timeline (from the git history)

| Date | Work |
|---|---|
| 2026-12-03 | First version of SAFWA: storefront, admin console, eight from-scratch techniques |
| 2026-12-04 | Demand model trained on real H&M transactions; GitHub repository connected |
| 2026-12-05 | Trained demand model served in the admin forecast; cross-validation for all 8 techniques; Complete the Look; admin product manager with image upload; admin ML analytics (sentiment, segments, sales) |
| 2026-12-06 | Customer geography (Online Retail II); stronger demand model (log units, one-step CV); product reviews scored by the sentiment model; SQLite product store; real admin auth; mock checkout and orders; admin Orders page and bulk actions; unified sign-in |
| 2026-12-07 | Real customer accounts; new home page with video hero; store catalogue replaced with Outfitters products and per-colour photos; size guide and AI Colour Match; black-and-white theme; H&M cleaning pipeline and EDA; per-category demand, RFM K-Means segments, recommender (MAP@12), churn with out-of-time test; admin Models page; prices in US dollars; before-vs-after cleaning reports for every dataset; **11-phase pipelines** with one file per phase; **Outfitters colour model removed**, Colour Match back to the rule; unused files removed: old scikit-learn templates and placeholder scripts, the replaced `ml/01`, `ml/03`–`ml/09` folders, and the old components ( `AssetGallery`, `BagDrawer`, `LookbookStrip`, the old features section, `SplitStudio`, old `Dashboard` page and `catalog.ts`, two unused videos, AI Studio leftovers, empty `database/` folder, docs for datasets never used) |
| 2026-12-08 | `ml/` reorganised with clear names: `models/` (trained single-script models), `analytics/` (sales summaries), `data_cleaning/` (was `preprocessing/`); the numbered folders were renamed by what they do, and each group has its own README; the unused profile-segments model (`11_segments`) and its `/api/ai/segments` endpoint were removed |
| 2026-12-08 | `ml/` arranged in workflow order: all data in `datasets/` (`raw/`, `cleaned/`, `samples/`), `data_cleaning/` split by dataset (`hm/`, `online_retail/`, `renttherunway/`) with reports beside the scripts, pipelines named by task (`size_fit_renttherunway`, `churn_hm`, `buy_again_online_retail`); `ml/README.md` opens with a step-by-step guide |
| 2026-12-08 | One churn model instead of two: `ml/models/churn_prediction` (Gradient Boosting, separate script) removed; the 11-phase `pipelines/churn_hm` model (Random Forest) now also feeds the ML Analytics churn panel. Phase 11 scores all 1,361,792 customers as of 2020-09-23 with calibrated probabilities (Platt scaling, Brier 0.165 → 0.109) and adds permutation feature importance; tree prediction in `np_ml.py` vectorised (same results, much faster) |
| 2026-12-08 | Code cleanup, stage 1: removed 8 unused npm packages (template leftovers), unused frontend code (`GarmentFallback.tsx`, `getHealth`, `matchRoute`, `productsByCategory`, `FEATURED`, colour-model type), unused API routes (`fit-size`, `fit-model-status`, `colour-palette`), dead backend helpers (`ai.color_matches`, `catalog.size_chart`), unused ML helpers, the empty `backend/app/api` package and the two old one-page planning docs; simplified `vite.config.ts` and `tsconfig.json`; added the missing `numpy` to `backend/requirements.txt` |
| 2026-12-08 | Code cleanup, stage 2: shared helpers instead of copies. `ml/pipelines/common/metrics.py` now holds the binary metrics, binary log loss and PSI (with its reference bins) used by the churn, buy-again and size-fit pipelines; `report.fmt_hp` is shared; `backend/app/services/db.py` opens all four SQLite stores. Phase 11 of all three pipelines reruns with identical outputs |
| 2026-12-08 | Code cleanup, stage 3: one size-fit service. `backend/app/services/fit_model.py` now loads the pipeline's saved `best_model.pkl` + `preprocessing.json` + `comparison.json` (like the churn and buy-again services); the five other `fit_*.py` services (about 370 lines) and seven per-algorithm JSON files (4.7 MB) removed. Phase 11 now checks the service on all 26,884 test rentals instead of 200, which found two old serving bugs, both fixed: implausible inputs (e.g. BMI 10.7) were not blanked as in training (the service now imports `BOUNDS` from `fit_data.py`), and the label was picked after rounding, so exact ties could differ. The service now matches the pipeline on every test rental |
| 2026-12-08 | Code cleanup, stage 4: docs brought up to date. `docs/ARCHITECTURE.md` described an old template (Next.js, PostgreSQL); it now shows the real system (React + Vite, FastAPI, SQLite, NumPy models loaded from saved artifacts). `docs/DATASETS.md` lists the three datasets actually used, with rows, licence and which models use each (the ModCloth file is not used). The two old planning notes in `ml/datasets/documentation/` are rewritten as real dataset notes, and a missing Online Retail II note is added. `ml/README.md`: old model numbers removed, the dataset table and endpoint list completed |
| 2026-12-08 | Renamed the project to SAFWA. The logo is the name SAFWA in the brand serif, kept in one component (`src/components/Logo.tsx`; copies in `public/brand/`, favicon `public/favicon.svg`) and used in the store header and footer and the admin sidebar, top bar and login |
| 2026-12-08 | Admin console shows only the models the store uses. The Overview fit table, the churn panel and the category-forecast table now show the served model (Gradient Boosting, Random Forest, Gradient Boosting + seasonal naive) next to the baselines it has to beat, instead of every algorithm tried. The full comparison of all eight algorithms stays in each pipeline's Phase 8 to 10 reports |
| 2026-12-08 | Admin console made easier to read. Every panel now carries a Data / Model strip (`src/admin/DataSource.tsx`): which dataset the numbers come from (H&M, RentTheRunway, Online Retail II, or the store's own catalogue, orders and reviews) and which trained model produced them, or that no model is involved (exact counts or fixed rules). SAFWA is a new store with no sales, fit or review history of its own yet, so each strip built on a public dataset says that SAFWA has no such data yet and uses that dataset instead; figures built on the catalogue's demo sales and stock are marked Demo figures. Page intros rewritten in plain language. The Dashboard's 'uplift with SAFWA forecasting' figure was removed: it was a fixed 11% of sales, not the output of any model; cost is now labelled as an estimate (38% of sales) |
| 2026-12-08 | Stock planner on Admin → Forecast: for each product, how many it will sell next month, how many to keep in stock so it does not run out, and how many to order. SAFWA has no sales history per product, so the planner applies the trained per-category demand model (H&M, Gradient Boosting + seasonal naive) to the product's sales last month and adds a safety buffer equal to the model's test error for that category (e.g. trousers: 100 sold → 120 predicted + 23 buffer = keep 143; with 50 in stock, order 93). The admin can try any product with their own numbers. It replaces the old reorder table, which was arithmetic on sell-through, not a model; its `byStyle` data was removed from `/api/ai/forecast-future` |
| 2026-12-08 | Review sentiment fixed and reviews split by type. The old model dropped "not" and "too" as filler words, so "don't like it" read like "like it", and its serving code removed the class prior, which pushed short reviews toward negative: "this is too good product" (5 stars) was listed as negative. Retrained (`ml/models/review_sentiment/train.py`, features in `text_features.py`, shared with the backend): negation marking, two-word phrases, evidence averaged per word so short and long reviews are scored alike, also trained on the reviews' one-line titles; class bias learned on validation. Eight candidates compared on the same 70/15/15 split, validated on full reviews and one-line titles; test macro F1 0.543 on reviews and 0.546 on titles, up from 0.493 / 0.482 for the previous version (baseline 0.320). Store reviews: the text decides when it leans positive or negative; when it is neutral the shopper's stars decide; reviews whose stars and words disagree are flagged; stored reviews are relabelled when the backend starts. Shoppers now choose whether a review is about the product or about shopping with SAFWA (delivery, packaging, service); SAFWA-experience reviews do not count toward the product's rating; Admin → ML Analytics shows the two kinds separately, with the latest reviews and filters for negative and stars-vs-words |

---

## 9. Rules for working on this project

- Run Python with `backend/.venv/Scripts/python.exe -I` from the project root folder.
- Start the backend: `backend/.venv/Scripts/python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8001`.
  Start the frontend: `npm run dev`. Restart the backend after retraining so new artifacts are read.
- Numbers shown in the UI must come from saved artifacts, never from placeholder values.
- Never commit datasets, `work/` files, `.db` files or secrets.

---

## 10. Still open (optional)

1. Phase 2 Virtual Try-On (the slot exists).
2. A trained colour-pairing model, if a proper outfit dataset is chosen for it later.
3. Richer garment features (cut, fabric, brand sizing) to push the fit model past about 0.44 macro F1.
