# Project Structure

```text
SAFWA/
├── src/                          storefront and admin console (React 19 + Vite + Tailwind 4)
│   ├── pages/                    Home, Shop, Product, Checkout, Orders, Wishlist, SignIn, TryVirtually
│   ├── components/               Header, Footer, ProductCard, ProductMedia, CartDrawer,
│   │                             SizeAdvisorModal, SizeGuideModal, ColourMatchModal, ProductReviews, …
│   ├── admin/                    Overview, Forecast, Analytics, Models, Products, Inventory, Orders, Rules
│   ├── api/safwa.ts              API client (every AI result says model or heuristic)
│   ├── data/                     products.ts, outfitters.json (store catalogue), rules.ts
│   ├── lib/                      API base, custom products, reviews, formatters
│   └── assets/images/            images used by Home and Try Virtually
│
├── backend/
│   ├── app/
│   │   ├── main.py               FastAPI routes (port 8001)
│   │   ├── config.py
│   │   ├── api/  schemas/
│   │   ├── data/                 catalog.py, outfitters_catalog.json, SQLite *.db (runtime, not committed)
│   │   └── services/             one module per model plus the stores (products, orders, reviews, customers)
│   └── tests/
│
├── ml/                           (read ml/README.md: the folders follow the workflow)
│   ├── datasets/                 1. data: raw/ and cleaned/ (not in git), samples/, documentation/
│   ├── data_cleaning/            2. cleaning + before-vs-after reports: hm/, online_retail/, renttherunway/
│   ├── exploratory_data_analysis/ 3. H&M exploration (charts, findings)
│   ├── common/                   4. np_ml.py (all 8 algorithms + preprocessing), fit_data.py
│   ├── pipelines/                5. 11-phase pipelines: size_fit_renttherunway/, churn_hm/,
│   │                                buy_again_online_retail/, common/ (shared phase code)
│   ├── models/                   6. single-script models: store_demand_forecast, demand_by_category,
│   │                                customer_rfm_segments, product_recommendations, review_sentiment
│   └── analytics/                7. sales_summary, sales_by_country (aggregations)
│
├── scripts/import_outfitters.py  imports the Outfitters product feed for the store UI
├── docs/                         project documentation (start with PROGRESS.md)
├── index.html  package.json  vite.config.ts  tsconfig.json
└── README.md
```
