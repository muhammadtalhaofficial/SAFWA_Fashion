# Analytics: summaries, not trained models

These scripts count and add up cleaned data for the admin console. Nothing is learned, so they are
kept apart from `models/`.

| Folder | What it produces | Dataset | Shown in |
|---|---|---|---|
| [`sales_summary/`](sales_summary/) | Monthly sales, best month, top and least sellers, top product types (`artifacts/sales.json`) | H&M (cleaned) | Admin · ML Analytics |
| [`sales_by_country/`](sales_by_country/) | Revenue by country (`artifacts/geography.json`) | UCI Online Retail II (cleaned) | Admin · ML Analytics |

```
backend/.venv/Scripts/python.exe ml/analytics/sales_summary/aggregate.py
backend/.venv/Scripts/python.exe ml/analytics/sales_by_country/aggregate.py
```
