"""Stock planner: how many units of a product to hold for next month so it does not sell out.

SAFWA has no sales history per product yet, so no model can be trained per product. The
planner reuses the trained per-category demand model (ml/models/demand_by_category,
Gradient Boosting + seasonal naive on H&M weekly sales) and applies it to one product:

    predicted next month = product's sales last month x (1 + category's forecast change)
    safety stock         = predicted x category's test WAPE (the model's measured error)
    recommended stock    = ceil(predicted + safety)
    units to order       = max(0, recommended stock - stock on hand)

"Next month" is the model's next 4 weeks. The category's forecast change is
forecast_next_4_weeks / units_last_4_weeks - 1, both saved in the artifact. A product's
sales last month is the admin's own number when given; otherwise the demo figure
(units sold over the past year / 12, the same monthly rate the inventory alerts use).
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

from ..data.catalog import PRODUCTS, get_product

_ARTIFACT = (
    Path(__file__).resolve().parents[3]
    / "ml" / "models" / "demand_by_category" / "artifacts" / "demand_by_category.json"
)

# The catalogue's unitsSold is a demo figure for the past year; one month is a twelfth of it.
MONTHS_OF_SALES = 12


@lru_cache(maxsize=1)
def _model() -> dict | None:
    if not _ARTIFACT.exists():
        return None
    return json.loads(_ARTIFACT.read_text(encoding="utf-8"))


def _category(model: dict, name: str) -> dict | None:
    c = model["per_category"].get(name)
    if not c or not c.get("units_last_4_weeks"):
        return None
    return {
        "name": name,
        "unitsLast4Weeks": c["units_last_4_weeks"],
        "forecastNext4Weeks": c["forecast_next_4_weeks"],
        "change": c["forecast_next_4_weeks"] / c["units_last_4_weeks"] - 1,
        "errorWape": c["test_wape_model"],
        "baselineWape": c["test_wape_best_baseline"],
    }


def _plan(p: dict, model: dict, last_month: float | None = None, on_hand: int | None = None) -> dict | None:
    cat = _category(model, p["category"])
    if cat is None:
        return None
    demo_last = round(p["unitsSold"] / MONTHS_OF_SALES)
    last = demo_last if last_month is None else max(0.0, float(last_month))
    stock = p["onHand"] if on_hand is None else max(0, int(on_hand))

    predicted = last * (1 + cat["change"])
    safety = predicted * cat["errorWape"]
    recommended = math.ceil(predicted + safety)
    to_order = max(0, recommended - stock)
    # Stock-out risk: can current stock cover the predicted month, and the buffer too?
    if stock >= recommended:
        risk = "covered"
    elif stock >= predicted:
        risk = "tight"  # covers the forecast but not a forecast miss
    else:
        risk = "stock-out"
    return {
        "productId": p["id"],
        "name": p["name"],
        "category": p["category"],
        "lastMonthUnits": round(last, 1),
        "lastMonthSource": "demo" if last_month is None else "entered",
        "onHand": stock,
        "categoryChange": round(cat["change"], 4),
        "predictedUnits": round(predicted),
        "safetyUnits": math.ceil(safety),
        "recommendedStock": recommended,
        "unitsToOrder": to_order,
        "risk": risk,
        "categoryErrorWape": cat["errorWape"],
        "categoryBaselineWape": cat["baselineWape"],
    }


def _meta(model: dict) -> dict:
    return {
        "model": model["model"],
        "dataset": model["dataset"],
        "forecastFrom": model["last_week"],
        "horizonWeeks": 4,
        "monthsOfSales": MONTHS_OF_SALES,
        "trainedAt": model.get("trained_at"),
    }


def plan_all() -> dict:
    model = _model()
    if model is None:
        return {"status": "unavailable"}
    rows = [r for p in PRODUCTS if (r := _plan(p, model)) is not None]
    rows.sort(key=lambda r: (-r["unitsToOrder"], r["name"]))
    cats = sorted({p["category"] for p in PRODUCTS})
    return {
        "status": "ok",
        **_meta(model),
        "categories": [c for name in cats if (c := _category(model, name)) is not None],
        "products": rows,
    }


def plan_one(product_id: str, last_month_units: float | None = None, on_hand: int | None = None) -> dict:
    model = _model()
    if model is None:
        return {"status": "unavailable"}
    p = get_product(product_id)
    if p is None:
        return {"status": "not-found"}
    row = _plan(p, model, last_month_units, on_hand)
    if row is None:
        return {"status": "no-category-model", "category": p["category"]}
    return {"status": "ok", **_meta(model), "plan": row}
