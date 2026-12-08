<p align="center"><img src="public/brand/safwa-logo.svg" alt="SAFWA" width="300" /></p>

# SAFWA: ML-First Fashion Store

SAFWA is a fashion e-commerce store with machine learning built in. It predicts size fit,
customer churn and demand, plans stock, groups customers into segments, recommends products
and reads the sentiment of reviews. The store is built with **React**, the API with
**FastAPI**, and every ML algorithm is written **from scratch in NumPy** (no scikit-learn,
no pandas).

![SAFWA home page](docs/images/store-home.png)

---

## How it works

```
 Public datasets ─▶ cleaning ─▶ training (offline) ─▶ saved models (artifacts/)
                                                          │ read-only
 Browser (React, :3000) ◀── REST / JSON ──▶ FastAPI (:8001) ──▶ SQLite databases
```

- **Training runs offline.** Each model is trained once by a script and saved as a file in
  an `artifacts/` folder (model weights in `.pkl`/`.json`, preprocessing settings, test scores).
- **The backend only serves.** FastAPI loads the saved models once and answers requests with
  NumPy. Retrain a model, restart the backend, and the store uses the new one.
- **The store and admin console** call the backend through one API client, `src/api/safwa.ts`.
- **SQLite** stores customer accounts, orders, reviews and admin-added products
  (`backend/app/data/*.db`, created at runtime, not in git).

---

## Features

**Storefront:** shop and product pages, **AI Size Finder** (trained fit model), **Colour Match**,
reviews with live sentiment, wishlist, cart, checkout and order history, customer accounts.

**Admin console** (`#/admin`, demo login `admin` / `safwa2024`, local only):

| Page | What it shows |
|---|---|
| Overview | Sales, demand forecast, stock alerts |
| Forecast | Store and per-category demand forecasts, **stock planner** (how much to order next month) |
| ML Analytics | Churn, customer segments, recommendations, review sentiment, flagged reviews |
| Models | Every trained model with its algorithm, dataset, test score and baseline |
| Products, Inventory, Orders, Rules | Store management |

---

## Screenshots

### The store

| Categories in Focus | Product page |
|---|---|
| ![Categories in Focus](docs/images/store-categories.png) | ![Product page](docs/images/store-product.png) |
| **AI Colour Match** (what goes with this piece) | **Customer reviews** (each scored live by the sentiment model) |
| ![AI Colour Match](docs/images/store-colour-match.png) | ![Customer reviews](docs/images/store-reviews.png) |
| **AI Size Finder: your measurements** | **AI Size Finder: the trained fit model's answer** |
| ![AI Size Finder form](docs/images/store-size-finder-form.png) | ![AI Size Finder result](docs/images/store-size-finder-result.png) |

### The admin console

| Models (every model, its test score and baseline) | Demand forecast |
|---|---|
| ![Admin Models page](docs/images/admin-models.png) | ![Demand forecast](docs/images/admin-forecast.png) |
| **Stock planner** | **Review sentiment** |
| ![Stock planner](docs/images/admin-stock-planner.png) | ![Review sentiment](docs/images/admin-reviews.png) |

---

## The ML models

All scores are on test data the model never saw, and each model must beat a simple baseline.

| Model | Algorithm | Dataset | Metric | Score | Baseline |
|---|---|---|---|---|---|
| Size fit (small / fit / large) | Gradient Boosting | RentTheRunway | Macro F1 | **0.437** | 0.281 |
| Churn (buys again in 30 days?) | Random Forest | H&M, 100,000 customers | F1 | **0.516** | 0.499 |
| Buy again in 90 days | Linear Regression | Online Retail II | F1 | **0.720** | 0.639 |
| Demand per category | Gradient Boosting + seasonal naive | H&M weekly sales | WAPE (lower is better) | **16.0%** | 18.6% |
| Demand, store total | Linear Regression (trend + seasonality) | H&M, 104 weeks | R² | **0.309** | — |
| Customer segments | K-Means, k = 4 | 1.34 M H&M customers | Variance explained | **17.4%** | 16.0% |
| Product recommendations | Gradient Boosting ranker | H&M purchases | MAP@12 | **0.0280** | 0.0088 |
| Review sentiment | Multinomial Naive Bayes | RentTheRunway reviews | Macro F1 | **0.543** | 0.320 |

The **stock planner** reuses the per-category demand model: next month's sales are last
month's sales scaled by the category's forecast change, plus a safety buffer equal to the
model's measured error.

### Evaluation

**All eight algorithms compared on validation data** (red bar = the best simple baseline):

| Size fit (macro F1) | Churn (F1) | Buy again (F1) |
|---|---|---|
| <img src="ml/pipelines/size_fit_renttherunway/charts/phase08_comparison.svg" alt="Size fit: algorithms compared" /> | <img src="ml/pipelines/churn_hm/charts/phase08_comparison.svg" alt="Churn: algorithms compared" /> | <img src="ml/pipelines/buy_again_online_retail/charts/phase08_comparison.svg" alt="Buy again: algorithms compared" /> |

**Final test of the served models:**

| Size fit: confusion matrix on the test set | Churn: F1 on training, validation, test and a later month |
|---|---|
| <img src="ml/pipelines/size_fit_renttherunway/charts/phase10_confusion_test.svg" alt="Size fit confusion matrix" /> | <img src="ml/pipelines/churn_hm/charts/phase10_generalisation.svg" alt="Churn generalisation" /> |

The churn scores barely drop from training (0.539) to a later month the model never saw
(0.496), so it is not overfitting.

**Customer segments** found by K-Means, shown on the first two principal components:

<img src="ml/models/customer_rfm_segments/charts/02_segments_pca.svg" alt="Customer segments (K-Means)" width="80%" />

### Algorithms written from scratch

Linear Regression, Logistic Regression, Gradient Descent, SVM, KNN, Decision Tree,
Random Forest and Gradient Boosting are implemented in NumPy (`ml/common/np_ml.py`),
along with K-Means and Naive Bayes. The three main models follow an **11-phase pipeline**,
one script per phase: loading, EDA, cleaning, preprocessing, 70/15/15 split, model
selection, training, evaluation, tuning, final test, and saving/deployment. All eight
algorithms are trained and compared in each pipeline, and the best on validation data is served.

---

## Datasets

| Dataset | Size | Used for |
|---|---|---|
| [H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data) (Kaggle) | 31.8 M purchases, 1.37 M customers | Churn, demand, segments, recommendations |
| [RentTheRunway clothing fit](https://cseweb.ucsd.edu/~jmcauley/datasets.html#clothing_fit) (UCSD) | 192,544 rentals with measurements and reviews | Size fit, review sentiment |
| [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) (UCI) | 1.07 M order lines | Buy again |

Datasets are not in the repo because of their size. Download them into `ml/datasets/raw/`
(see [docs/DATASETS.md](docs/DATASETS.md)).

### Why the store's products come from Outfitters

The H&M dataset is huge: on top of the purchase tables it includes **about 29 GB of
product images**. That is too large to download, store and serve for a store demo, so only
H&M's purchase tables (`transactions_train.csv`, `customers.csv`, `articles.csv`) are used,
for training. The products shown in the store (names, prices, colours, sizes and photos) come
instead from the public **Outfitters** product feed (outfitters.com.pk), imported by
`scripts/import_outfitters.py`.

The Outfitters data is used for the store's look only; **no model is trained on it**.
Product data and images belong to Outfitters and are used for academic demonstration only.
Units sold and stock levels are demo figures, since real ones are not public.

---

## Run it

**1. Frontend** (needs Node.js)

```bash
npm install --legacy-peer-deps
npm run dev
```

Opens at http://localhost:3000.

**2. Backend** (needs Python with NumPy and the packages in `backend/requirements.txt`)

```bash
python -m venv backend/.venv
backend/.venv/Scripts/pip install -r backend/requirements.txt
backend/.venv/Scripts/python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8001
```

API docs at http://127.0.0.1:8001/docs. Tell the frontend where the backend is by
creating `.env.local` with `VITE_API_BASE=http://127.0.0.1:8001`.

**3. Retrain a model** (after downloading the datasets)

```bash
# 11-phase pipelines: run phase01 ... phase11 in order
backend/.venv/Scripts/python.exe -I ml/pipelines/size_fit_renttherunway/phase01_collection_loading.py

# single-script models
backend/.venv/Scripts/python.exe -I ml/models/review_sentiment/train.py
```

The H&M models need the cleaned files first (`ml/data_cleaning/`).

---

## Project structure

```text
├── src/                  React store
│   ├── pages/            Home, Shop, Product, Checkout, Orders, Wishlist, SignIn
│   ├── admin/            admin console pages and panels
│   ├── components/       header, footer, product card, size finder, reviews…
│   └── api/safwa.ts      every call to the backend
├── backend/app/
│   ├── main.py           all API routes
│   ├── services/         one service per model and store feature
│   └── data/             product catalogue + SQLite databases
├── ml/
│   ├── common/           the algorithms in NumPy
│   ├── data_cleaning/    cleaning rules per dataset
│   ├── pipelines/        11-phase pipelines (size fit, churn, buy again)
│   └── models/           single-script models (demand, segments, recommendations, sentiment)
├── docs/                 architecture, datasets, preprocessing, ML notes, progress
└── scripts/              catalogue import
```

| File type | Meaning |
|---|---|
| `.py` | Python: backend and ML code |
| `.ts` / `.tsx` | TypeScript / React: the website |
| `.json` | Saved model settings, scores, catalogue data |
| `.pkl` | Saved trained model |
| `.md` | Documentation and the per-phase reports |

---

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): how the parts fit together
- [docs/ML_MODELS.md](docs/ML_MODELS.md) and [ml/README.md](ml/README.md): models in detail
- [ml/pipelines/README.md](ml/pipelines/README.md): the 11-phase pipeline
- [docs/DATASETS.md](docs/DATASETS.md): datasets and how to get them
- [docs/PROGRESS.md](docs/PROGRESS.md): everything done so far, with dates

## Not done yet

- **Virtual try-on:** the Try Virtually page exists, but no try-on model is connected yet.
- SAFWA has no sales or review history of its own, so the models learn from public datasets.
