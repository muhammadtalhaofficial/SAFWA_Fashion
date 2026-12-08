# System Architecture

SAFWA has three parts: a React storefront and admin console, a FastAPI backend, and the
ML code that trains every model the backend serves. Everything runs locally on one machine.

```text
React 19 + Vite + Tailwind 4 (src/)            port 3000
  store:  Home, Shop, Product (Size Finder, Colour Match, reviews),
          Try Virtually, Wishlist, Checkout, Orders, Sign in
  admin:  Overview, Products, Inventory, Orders, Forecast,
          ML Analytics, Models, Rules            (#/admin/...)
        |
        |  REST / JSON  (src/api/safwa.ts)
        v
FastAPI (backend/app/main.py)                  port 8001
  /api/ai/*         model predictions and model reports
  /api/admin/*      admin sign-in
  /api/customers/*  customer accounts
  /api/products/*   products added in the admin console
  /api/orders, /api/reviews
        |
        +-- services/  one module per feature
        |     fit_model.py      size fit (RentTheRunway pipeline)
        |     hm_churn.py       churn (H&M pipeline)
        |     retail_repeat.py  buy again (Online Retail II pipeline)
        |     stock_planner.py  next month's stock per product (category demand model)
        |     models_overview.py, analytics.py, colour_match.py, ai.py
        |     auth.py           HMAC-signed session tokens
        |
        +-- SQLite (backend/app/data/, not in git, via services/db.py)
        |     customers.db, orders.db, custom_products.db, reviews.db
        |
        +-- reads saved model artifacts (read-only)
              ml/pipelines/<dataset>/artifacts/
              ml/models/<model>/artifacts/

ML training (ml/), run by hand, offline
  datasets/raw -> data_cleaning -> pipelines (11 phases) / models (train.py)
  -> artifacts/ + reports/
```

## How a model reaches the store

1. A pipeline (`ml/pipelines/<dataset>/phase01…phase11`) or a training script
   (`ml/models/<model>/train.py`) trains the model and writes its artifact and report.
2. The backend service for that feature loads the artifact once (`lru_cache`) and
   answers requests with NumPy only. No model is trained or reloaded per request.
3. `models_overview.py` reads every artifact, so the Admin → Models page always shows
   the numbers of the model that is actually saved.

See [ML_FLOWS.md](ML_FLOWS.md) for each model's path from data to screen, and
[ML_MODELS.md](ML_MODELS.md) for the models themselves.

## Machine constraint

Windows Application Control on the development machine blocks pandas, scikit-learn and
joblib. All algorithms are written from scratch in NumPy (`ml/common/np_ml.py`,
`ml/pipelines/*/models.py`), and data is read with the standard library.

## Performance

- Models and their preprocessing are loaded once per process and cached.
- Large H&M files are streamed in chunks (`hm_lib.iter_table`) instead of read whole.
- Heavy work (cleaning, training, scoring every customer) happens offline in the
  pipelines; the backend only serves saved results.
- Product images are lazy-loaded in the store.

## Security

- Admin and customer sessions use short-lived HMAC-signed tokens that carry their role.
- Customer passwords are stored hashed, never in plain text.
- `SAFWA_ADMIN_USER`, `SAFWA_ADMIN_PASSWORD` and `SAFWA_AUTH_SECRET` come from the
  environment. The defaults in `backend/app/config.py` are for local development only
  and must be replaced in any real deployment.
- Request bodies are validated by Pydantic schemas (`backend/app/schemas/`).
- Databases, `.env` files and raw datasets are kept out of git.
