"""Demand forecasting with from-scratch Linear Regression on H&M sales history.

Streams transactions_train.csv (stdlib csv — no pandas) into a weekly demand
series, fits a trend + seasonality linear model with TIME-AWARE validation
(train on the earlier weeks, test on the later ones — no leakage), forecasts the
next weeks with a confidence band, and saves artifacts the admin can serve.

Run (after placing the CSV):
  backend/.venv/Scripts/python.exe ml/models/store_demand_forecast/train.py
"""

from __future__ import annotations

import csv
import json
import math
import os
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "ml"))

import numpy as np

from common.np_ml import LinearRegression, mae, r2, rmse

RAW_CANDIDATES = [
    ROOT / "ml/datasets/raw/transactions_train.csv",
    # Kaggle "download all" lays each file out as <name>.csv/<name>.csv:
    ROOT / "ml/datasets/raw/H&M Personalized Fashion Recommendations/transactions_train.csv/transactions_train.csv",
    ROOT / "ml/datasets/raw/transactions_train.csv.zip",  # handled: tell user to unzip
]
WEEKLY_CSV = ROOT / "ml/datasets/cleaned/hm_demand_weekly.csv"
ARTIFACTS = ROOT / "ml/models/store_demand_forecast/artifacts"
HORIZON = 12  # weeks to forecast ahead

DOWNLOAD_HINT = (
    "H&M transactions not found. Download transactions_train.csv (~3.5GB) from\n"
    "  https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data\n"
    "and place it (unzipped) at: ml/datasets/raw/transactions_train.csv"
)


def aggregate_weekly() -> list[dict]:
    """Stream the transactions CSV into a sorted weekly units/revenue series."""
    raw = next((p for p in RAW_CANDIDATES if p.exists() and p.suffix == ".csv"), None)
    if raw is None:
        raise FileNotFoundError(DOWNLOAD_HINT)

    buckets: dict[tuple[int, int], dict] = {}
    print(f"Streaming {raw.name} (this takes a few minutes)...")
    with open(raw, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        i_dat = header.index("t_dat")
        i_price = header.index("price") if "price" in header else None
        rows = 0
        for row in reader:
            rows += 1
            try:
                d = date.fromisoformat(row[i_dat])
            except (ValueError, IndexError):
                continue
            iso = d.isocalendar()  # (year, week, weekday)
            key = (iso[0], iso[1])
            b = buckets.get(key)
            if b is None:
                b = buckets[key] = {"units": 0, "revenue": 0.0, "year": iso[0], "week": iso[1]}
            b["units"] += 1
            if i_price is not None:
                try:
                    b["revenue"] += float(row[i_price])
                except (ValueError, IndexError):
                    pass
            if rows % 5_000_000 == 0:
                print(f"  ...{rows:,} rows")
    print(f"Done: {rows:,} transactions across {len(buckets):,} weeks.")

    series = [buckets[k] for k in sorted(buckets)]
    # Trim the first/last weeks (often partial) to avoid skew.
    series = series[1:-1] if len(series) > 4 else series
    WEEKLY_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(WEEKLY_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["year", "week", "units", "revenue"])
        w.writeheader()
        for b in series:
            w.writerow({k: b[k] for k in ["year", "week", "units", "revenue"]})
    return series


def load_weekly() -> list[dict]:
    if WEEKLY_CSV.exists():
        print(f"Using cached weekly series: {WEEKLY_CSV.name}")
        with open(WEEKLY_CSV, "r", encoding="utf-8") as f:
            return [
                {"year": int(r["year"]), "week": int(r["week"]),
                 "units": int(r["units"]), "revenue": float(r["revenue"])}
                for r in csv.DictReader(f)
            ]
    return aggregate_weekly()


def features(t_norm: float, woy: int) -> list[float]:
    """Trend + two yearly-seasonality harmonics."""
    ang = 2 * math.pi * (woy - 1) / 52.0
    return [t_norm, math.sin(ang), math.cos(ang), math.sin(2 * ang), math.cos(2 * ang)]


def main():
    series = load_weekly()
    n = len(series)
    if n < 20:
        raise SystemExit(f"Only {n} weeks aggregated — need a fuller history to forecast.")

    units = np.array([b["units"] for b in series], dtype=float)
    X = np.array([features(i / n, series[i]["week"]) for i in range(n)], dtype=float)
    # Model weekly units on the LOG scale: demand is positive and right-skewed,
    # so variance grows with the level. Fitting log-units stabilises that, keeps
    # forecasts positive, and gives an asymmetric (multiplicative) band — a
    # better fit than raw least squares. Predictions are exp()-ed back to units.
    ylog = np.log(units)

    # Time-aware split: earlier 80% train, later 20% test (chronological).
    n_tr = int(n * 0.8)
    Xtr, ytr_log = X[:n_tr], ylog[:n_tr]
    yte = units[n_tr:]

    model = LinearRegression(l2=1.0).fit(Xtr, ytr_log)
    pred_te = np.exp(model.predict(X[n_tr:]))  # back to units
    metrics = {
        "mae": round(mae(yte, pred_te), 1),
        "rmse": round(rmse(yte, pred_te), 1),
        "r2": round(r2(yte, pred_te), 4),
        "mae_pct": round(mae(yte, pred_te) / yte.mean() * 100, 1),
    }
    resid_std = float(np.std(ylog - model.predict(X)))  # residual std in LOG space

    print(f"\nWeeks: {n} (train {n_tr}, test {n - n_tr})")
    print("Test metrics (back-transformed to units):", metrics)

    # In-sample fitted line + forward forecast with a multiplicative 95% band.
    fitted = np.exp(model.predict(X))
    last_week = series[-1]["week"]
    forecast = []
    for h in range(1, HORIZON + 1):
        woy = ((last_week - 1 + h) % 52) + 1
        t_norm = (n - 1 + h) / n
        yhat_log = float(model.predict(np.array([features(t_norm, woy)]))[0])
        forecast.append({
            "week_ahead": h,
            "predicted_units": round(math.exp(yhat_log)),
            "lower": round(math.exp(yhat_log - 1.96 * resid_std)),
            "upper": round(math.exp(yhat_log + 1.96 * resid_std)),
        })

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    blob = {
        "model": "linear_regression",
        "task": "demand forecasting (weekly units)",
        "dataset": "H&M Personalized Fashion Recommendations (Kaggle)",
        "weeks": n,
        "split": {"train": n_tr, "test": n - n_tr, "strategy": "time-aware (chronological)"},
        "feature_names": ["trend", "sin_1y", "cos_1y", "sin_2y", "cos_2y"],
        "target_transform": "log",
        "coef": model.coef_.tolist(),  # [bias, trend, ...] in LOG space
        "l2": model.l2,
        "resid_std_log": round(resid_std, 4),
        "metrics": metrics,
        "trained_at": date.today().isoformat(),
        "total_units": int(units.sum()),
        "history": [
            {"year": series[i]["year"], "week": series[i]["week"],
             "actual": int(units[i]), "fitted": round(float(fitted[i]))}
            for i in range(n)
        ],
        "forecast": forecast,
        "note": "Log-units trend + yearly seasonality (2 harmonics), time-aware validation; multiplicative 95% band.",
    }
    (ARTIFACTS / "demand_lr.json").write_text(json.dumps(blob), encoding="utf-8")
    print(f"Saved: {ARTIFACTS}/demand_lr.json  (history {n} weeks + {HORIZON}-week forecast)")


if __name__ == "__main__":
    main()
