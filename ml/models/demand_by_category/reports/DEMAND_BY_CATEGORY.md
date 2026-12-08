# Demand forecasting per category (H&M)

Generated 2026-12-07 by `ml/models/demand_by_category/train.py` from `ml/datasets/cleaned/hm/hm_weekly_category.csv`.

- 17 store categories x 104 full weeks (2018-09-24 to 2020-09-14).
- Hyper-parameters tuned on 2020-01-13 to 2020-04-27; results below are on the untouched test weeks 2020-05-04 to 2020-09-14.
- Retrained every 4 weeks on all earlier weeks (expanding window). **h=1** predicts next week from last week's real sales; **h=1-4** predicts each 4-week block from its start (1 to 4 weeks ahead), which is how the forecast is used. Forecasts are direct (weeks-ahead is a feature), not recursive.
- Metric: WAPE = sum|forecast - actual| / sum actual (lower is better).

## Results on the test weeks

| Method | Type | WAPE h=1 | WAPE h=1-4 | h=2 | h=3 | h=4 | Bias h=1-4 | Store categories only | Tuning WAPE |
|---|---|---|---|---|---|---|---|---|---|
| Seasonal naive, level-adjusted | baseline | 18.6% | 20.3% | 22.0% | 22.3% | 20.2% | -3.2% | 19.9% | 21.4% |
| Seasonal naive (same week last year) | baseline | 21.5% | 21.5% | 22.5% | 21.5% | 20.9% | +10.0% | 21.0% | 30.1% |
| Gradient Boosting + seasonal naive (average) **(served)** | combination | 16.0% | 21.7% | 22.7% | 24.9% | 23.2% | -4.0% | 20.7% | 19.3% |
| Linear Regression (ridge) + seasonal naive (average) | combination | 16.9% | 21.9% | 22.6% | 24.0% | 24.0% | -3.7% | 21.1% | 19.9% |
| Linear Regression (ridge) | model | 17.6% | 25.4% | 25.5% | 27.7% | 30.0% | -4.2% | 24.4% | 21.3% |
| Gradient Boosting | model | 17.0% | 26.2% | 25.4% | 31.1% | 29.9% | -4.8% | 25.0% | 22.0% |
| Moving average (4 weeks) | baseline | 27.0% | 31.4% | 28.9% | 34.2% | 41.0% | +1.9% | 30.7% | 24.1% |
| Naive (last week) | baseline | 20.6% | 38.4% | 41.2% | 40.8% | 44.6% | +7.1% | 36.8% | 22.6% |

The served method is chosen by its **tuning-window** error, not the test error, so the test numbers are an honest estimate. Served: **Gradient Boosting + seasonal naive (average)** {'n_estimators': 200, 'learning_rate': 0.05, 'max_depth': 2, 'min_leaf': 15}. Against the best baseline (Seasonal naive, level-adjusted) its next-week error (h=1) is 13.7% lower and its 1-4-week error is 6.8% higher.

Reading: the learned models add the most one week ahead, where recent sales carry signal. Further ahead, last year's pattern scaled to this year's level is hard to beat with only one previous year to learn from; averaging the model with that baseline keeps most of the one-week gain.

## Per category (test weeks, h=1-4)

| Category | In store | Model WAPE | Best baseline WAPE | Last 4 weeks | Forecast next 4 weeks | Change |
|---|---|---|---|---|---|---|
| Sweaters | yes | 40.1% | 40.5% | 157,211 | 241,864 | +53.8% |
| Trousers | yes | 18.4% | 15.0% | 146,545 | 175,994 | +20.1% |
| T-Shirts | yes | 12.4% | 11.4% | 139,179 | 146,395 | +5.2% |
| Underwear & Nightwear | no | 11.2% | 9.0% | 117,794 | 146,977 | +24.8% |
| Dresses | yes | 23.6% | 23.0% | 81,147 | 97,393 | +20.0% |
| Shirts | yes | 19.2% | 18.5% | 80,741 | 99,231 | +22.9% |
| Outerwear | yes | 30.0% | 30.1% | 61,816 | 82,903 | +34.1% |
| Accessories | yes | 11.4% | 12.7% | 52,632 | 64,791 | +23.1% |
| Activewear | yes | 13.4% | 13.0% | 51,341 | 51,209 | -0.3% |
| Jeans | yes | 22.4% | 24.1% | 44,570 | 48,167 | +8.1% |
| Sweatshirts | yes | 45.1% | 39.7% | 31,781 | 41,038 | +29.1% |
| Skirts | yes | 23.6% | 21.5% | 25,539 | 31,802 | +24.5% |
| Swimwear | no | 38.7% | 33.9% | 20,384 | 12,469 | -38.8% |
| Footwear | yes | 16.7% | 18.6% | 18,501 | 21,067 | +13.9% |
| Other | no | 22.7% | 23.4% | 18,021 | 21,600 | +19.9% |
| Shorts | yes | 32.2% | 31.3% | 7,643 | 4,760 | -37.7% |
| Polos | yes | 16.2% | 18.5% | 1,391 | 1,463 | +5.2% |

## Features

Target: log(1 + units) minus the log 4-week mean before the forecast origin. Features (all from weeks before the predicted week): lag1 - mean4, lag2 - mean4, lag4 - mean4, last year's move to the target week, year-on-year level change (4 weeks), has last year, sin(week), cos(week), sin(2·week), cos(2·week), level (log mean4), category (one-hot).

Why these: the EDA found weekly sales partly follow the previous weeks (r = 0.39) and more closely follow the same week a year earlier (r = 0.54), so the model gets recent lags and last year's seasonal bump. Working on log units relative to the recent mean lets one pooled model serve categories that differ 100x in size.

## What we tried (and why the final design is per-horizon)

Same data, same weeks, same metric (test WAPE 1-4 weeks ahead):

| Design | Best model | Best model WAPE | Seasonal naive, level-adjusted |
|---|---|---|---|
| 1 · one-week model fed its own predictions (recursive) | Gradient Boosting | 23.5% (h=1: 16.5%) | 20.3% |
| 2 · one model for all horizons, h as a feature | Gradient Boosting | 24.4% | 20.3% |
| 3 · learn only the correction to the seasonal baseline (residual) | Gradient Boosting | 25.1% | 20.3% |

Design 1 showed the models are strong one week ahead but errors pile up when they feed on their own predictions. Design 3 had too few weeks with a previous year to learn from (about 28, most of them in the spring 2020 closures). The final design trains one model per horizon on all weeks and also tests each model averaged with the seasonal baseline.

## Limits

- Only two years of history: the seasonal signal comes from a single previous year.
- Spring 2020 (store closures) is in the training data and is unusual; it widens the errors.
- Intervals: 80% interval from the chosen method's test errors 1-4 weeks ahead (log scale, per step; steps beyond 4 widen with sqrt(h/4)).
