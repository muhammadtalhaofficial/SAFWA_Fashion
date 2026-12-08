# 15 · Demand forecasting per category (H&M)

Forecasts weekly units for each of the 17 store categories, 1 to 12 weeks ahead, from
the cleaned H&M data (`ml/data_cleaning`). Served to the admin console
(Forecast page, "Demand per category") through `GET /api/ai/demand-by-category`.

```bash
backend/.venv/Scripts/python.exe ml/models/demand_by_category/train.py   # about 1 minute
```

| File | What it is |
|---|---|
| [`train.py`](train.py) | data loading, features, Ridge and Gradient Boosting (NumPy), baselines, backtest, forecast |
| [`reports/DEMAND_BY_CATEGORY.md`](reports/DEMAND_BY_CATEGORY.md) | results: every method on the same test weeks, per-category errors, what we tried |
| [`artifacts/demand_by_category.json`](artifacts/demand_by_category.json) | what the backend serves: comparison, per-category history, backtest and forecast |

## Method in short

- **Data:** `hm_weekly_category.csv`, segments summed per category, 104 full weeks.
- **Target:** log(1 + units) relative to the mean of the 4 weeks before the forecast is made,
  so one pooled model serves categories that differ 100x in size.
- **Features:** recent lags, last year's move to the target week, year-on-year level change,
  week-of-year (sin, cos), level, category. Only weeks before the forecast date are used.
- **Models:** one direct model per weeks-ahead h (Ridge Linear Regression, Gradient Boosting),
  each also averaged with the level-adjusted seasonal naive forecast.
- **Baselines:** last week, 4-week average, same week last year, same week last year scaled
  to this year's level.
- **Validation:** tuning weeks 2020-01-13 to 2020-04-27 choose hyper-parameters and the served
  method; test weeks 2020-05-04 to 2020-09-14 are only reported. Retrained every 4 weeks on all
  earlier weeks.

## Result (test weeks)

| | Error next week (WAPE) | Error 1 to 4 weeks |
|---|---|---|
| **Served: Gradient Boosting + seasonal naive** | **16.0%** | 21.7% |
| Best baseline (seasonal naive, level-adjusted) | 18.6% | **20.3%** |

The model cuts next-week error by 13.7%. Two to four weeks ahead, last year's pattern
scaled to this year's level is slightly better: with only one previous year (and spring
2020 store closures inside it) the models cannot yet learn seasonality better than copying
it. The served method was fixed on the tuning weeks before the test weeks were looked at.
