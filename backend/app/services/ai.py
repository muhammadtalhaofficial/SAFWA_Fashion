"""SAFWA AI service layer.

These are the *baseline* engines that run server-side over the real catalogue
and inventory — a genuine integration the frontend can light up today. They are
deliberately transparent (size-chart matching, similar-product scoring, velocity
projection), not trained ML artifacts. Each response carries a `method` label and
`trained: false` so the UI never overstates what produced it; swap the internals
for evaluated model artifacts without changing these interfaces or the frontend.
"""

from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path

from ..data.catalog import PRODUCTS, get_product

# Trained Linear Regression demand model (written by ml/models/store_demand_forecast/train.py).
_DEMAND_LR = Path(__file__).resolve().parents[3] / "ml" / "models" / "store_demand_forecast" / "artifacts" / "demand_lr.json"


def _load_demand() -> dict | None:
    """Return the trained demand artifact if it has a usable history + forecast."""
    try:
        if _DEMAND_LR.exists():
            d = json.loads(_DEMAND_LR.read_text(encoding="utf-8"))
            if isinstance(d, dict) and d.get("history") and d.get("forecast"):
                return d
    except Exception:
        pass
    return None

# --- Inventory rules (shared with the admin Rules page) ------------------
REORDER_AT = 0.8
MARKDOWN_AT = 0.4


def _sell_through(product: dict) -> float:
    produced = product["unitsSold"] + product["onHand"]
    return product["unitsSold"] / produced if produced else 0.0


def _classify(st: float) -> str:
    if st >= REORDER_AT:
        return "Reorder"
    if st <= MARKDOWN_AT:
        return "Markdown"
    return "Hold"


# -------------------------------------------------------------------------
# 1 · Size & fit  — size-chart baseline (to be replaced by a fit classifier)
# -------------------------------------------------------------------------
def _status_for(value: float, lo: float, hi: float) -> str:
    if value < lo:
        return "tight"
    if value > hi:
        return "loose"
    return "perfect"


_BOTTOM_CATS = {"jeans", "trousers", "shorts", "skirts"}
_BOTTOM_NAME = ("trouser", "short", "legging", "jogger", "pant", "skirt", "jean")


def _measure_keys(product: dict) -> list[tuple[str, str]]:
    """Which body measurements decide the size: bottoms by waist + hips, tops by chest + waist."""
    cat = (product.get("category") or "").lower()
    name = (product.get("name") or "").lower()
    if cat in _BOTTOM_CATS or (cat == "activewear" and any(w in name for w in _BOTTOM_NAME)):
        return [("Waist", "waist"), ("Hips", "hips")]
    if cat == "dresses":
        return [("Chest", "chest"), ("Waist", "waist"), ("Hips", "hips")]
    return [("Chest", "chest"), ("Waist", "waist")]


def size_recommendation(product_id: str, chest: float, waist: float, hips: float, in_stock: list[str] | None = None):
    product = get_product(product_id)
    if product is None:
        return {"status": "model_not_connected", "message": f"Unknown product {product_id}"}
    if product.get("advisor") is False:
        return {"status": "not_applicable", "message": "Body-measurement sizing does not apply to this item."}

    keys = _measure_keys(product)
    values = {"chest": chest, "waist": waist, "hips": hips}
    chart = product["sizeChart"]
    order = [r["size"] for r in chart]

    def available(r: dict) -> bool:
        return r["inStock"] and (in_stock is None or r["size"].upper() in in_stock)

    scored = []
    for row in chart:
        penalty = 0.0
        for _, key in keys:
            value = values[key]
            lo, hi = row[key]
            mid = (lo + hi) / 2
            half = (hi - lo) / 2 or 1
            penalty += abs(value - mid) / half
        scored.append((penalty, row))
    scored.sort(key=lambda s: s[0])

    # The best-fitting size is the recommendation even when it is sold out in the
    # chosen colour (the shopper is told); the alternative is always one they can buy.
    best_penalty, best = scored[0]
    alt = next((r for _, r in scored if available(r) and r["size"] != best["size"]), None)
    direction = None
    if alt is not None:
        direction = "larger" if order.index(alt["size"]) > order.index(best["size"]) else "smaller"

    def line(label: str, key: str):
        lo, hi = best[key]
        value = values[key]
        return {
            "label": label,
            "recommended": [lo, hi],
            "yours": value,
            "status": _status_for(value, lo, hi),
        }

    per_measure = len(keys)
    confidence = max(0.55, min(0.96, 1 - best_penalty / (2 * per_measure)))

    return {
        "recommendedSize": best["size"],
        "recommendedAvailable": available(best),
        "alternativeSize": alt["size"] if alt else None,
        "alternativeDirection": direction,
        "confidence": round(confidence, 3),
        "lines": [line(label, key) for label, key in keys],
        "method": "size-chart matching",
        "trained": False,
    }


# -------------------------------------------------------------------------
# 2 · Similar-product recommendation — attribute KNN baseline
# -------------------------------------------------------------------------
def recommendations(product_id: str, limit: int = 4):
    product = get_product(product_id)
    if product is None:
        return {"item_ids": []}

    def score(p: dict) -> int:
        s = 0
        if p["category"] == product["category"]:
            s += 2
        if p["gender"] == product["gender"]:
            s += 1
        pf = p["colors"][0]["family"] if p["colors"] else None
        bf = product["colors"][0]["family"] if product["colors"] else None
        if pf and pf == bf:
            s += 1
        return s

    candidates = [p for p in PRODUCTS if p["id"] != product_id and p["onHand"] > 0]
    ranked = sorted(candidates, key=score, reverse=True)[:limit]
    return {"item_ids": [p["id"] for p in ranked], "method": "attribute KNN", "trained": False}


# -------------------------------------------------------------------------
# 3 · Demand forecasting — served by the TRAINED Linear Regression model.
#
# The time-series charts below show the real demand artifact (weekly units,
# actual vs fitted / forecast + band). The $ totals and sell-through signals are
# computed from the SAFWA catalogue (labelled `trained: false` where they are not
# the model). Per-product stock levels: services/stock_planner.py.
# -------------------------------------------------------------------------
_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _week_label(h: dict) -> str:
    return f"W{int(h.get('week', 0)):02d}"


def _catalogue_signals() -> list[dict]:
    """Real per-product sell-through + action, from live catalogue data."""
    signals = []
    for p in PRODUCTS:
        st = _sell_through(p)
        signals.append(
            {
                "productId": p["id"],
                "sellThrough": round(st, 4),
                "action": _classify(st),
                "nextMonthUnits": round((p["unitsSold"] / 12) * (0.8 + st * 0.6)),
            }
        )
    signals.sort(key=lambda s: s["sellThrough"], reverse=True)
    return signals


def forecast():
    """Overview: real catalogue $ totals + sell-through signals, and a time-series
    that is the TRAINED demand model's fitted-vs-actual history (not synthetic)."""
    total_units = sum(p["unitsSold"] for p in PRODUCTS)
    total_sales = sum(p["unitsSold"] * p["priceUsd"] for p in PRODUCTS)
    total_cost = round(total_sales * 0.38)
    signals = _catalogue_signals()

    demand = _load_demand()
    if demand:
        tail = demand["history"][-12:]
        series = [
            {"month": _week_label(h), "actual": int(h["actual"]), "model": int(h["fitted"]), "plan": int(h["fitted"])}
            for h in tail
        ]
        return {
            "totalSalesUsd": total_sales,
            "totalUnits": total_units,
            "totalCostUsd": total_cost,
            "series": series,
            "seriesUnits": "weekly units",
            "seriesLabel": f"{demand.get('dataset', 'demand')} · trained LR (actual vs fitted)",
            "signals": signals,
            "method": "Linear Regression (trained)",
            "dataset": demand.get("dataset", ""),
            "trained": True,
        }

    # Fallback (no trained artifact on disk): transparent seasonal baseline.
    series = []
    for i, month in enumerate(_MONTHS):
        wave = 50 + 24 * math.sin((i / 11) * math.pi * 1.6) + (i % 3) * 4
        actual = round(wave)
        model = round(actual * (0.95 + 0.06 * math.cos(i)))
        plan = round(actual * (0.78 + 0.1 * math.sin(i * 1.3)))
        series.append({"month": month, "plan": plan, "model": model, "actual": actual})
    return {
        "totalSalesUsd": total_sales,
        "totalUnits": total_units,
        "totalCostUsd": total_cost,
        "series": series,
        "seriesUnits": "index",
        "seriesLabel": "Seasonal baseline (no trained model on disk)",
        "signals": signals,
        "method": "demand baseline",
        "trained": False,
    }


# -------------------------------------------------------------------------
# 3b · Forward forecast — the trained model's real forecast + 95% band.
# -------------------------------------------------------------------------
def _rolling_month(offset: int) -> str:
    m = date.today().month + offset
    return _MONTHS[(m - 1) % 12]


def forecast_future(horizon: int = 6):
    """The forward chart/KPIs are the trained model's real forecast (weekly units,
    with its 95% band). Per-product stock levels: services/stock_planner.py."""
    demand = _load_demand()

    if demand:
        hist = demand["history"]
        fc = demand["forecast"][: max(1, horizon)]
        tail = hist[-12:]
        series = [
            {"month": _week_label(h), "actual": int(h["actual"]), "forecast": None, "lower": None, "upper": None, "isFuture": False}
            for h in tail
        ]
        if series and tail:
            series[-1]["forecast"] = int(tail[-1].get("fitted", tail[-1]["actual"]))
        for f in fc:
            series.append(
                {
                    "month": f"+{f['week_ahead']}w",
                    "actual": None,
                    "forecast": int(f["predicted_units"]),
                    "lower": int(f["lower"]),
                    "upper": int(f["upper"]),
                    "isFuture": True,
                }
            )
        projected_units = sum(int(f["predicted_units"]) for f in fc)
        rels = [((f["upper"] - f["lower"]) / 2) / f["predicted_units"] for f in fc if f["predicted_units"]]
        confidence = max(0.5, min(0.95, 1 - (sum(rels) / len(rels) if rels else 0.3)))
        return {
            "horizonWeeks": len(fc),
            "projectedUnits": projected_units,
            "projectedSalesUsd": 0,  # model predicts units only — no fabricated $
            "confidence": round(confidence, 3),
            "r2": demand.get("metrics", {}).get("r2"),
            "series": series,
            "seriesUnits": "weekly units",
            "dataset": demand.get("dataset", ""),
            "method": "Linear Regression — trained (weekly demand)",
            "trained": True,
        }

    # Fallback (no trained artifact): transparent catalogue-velocity projection.
    past_n = 6
    total_units = sum(p["unitsSold"] for p in PRODUCTS)
    base = total_units / 12
    weighted_price = (
        sum(p["priceUsd"] * p["unitsSold"] for p in PRODUCTS) / total_units if total_units else 0
    )
    series = []
    for i in range(-past_n, 0):
        seasonal = 1 + 0.18 * math.sin((i / 6) * math.pi)
        noise = 1 + (((i * 37) % 7 + 7) % 7 - 3) / 60
        units = round(base * seasonal * noise)
        series.append(
            {"month": _rolling_month(i), "actual": units, "forecast": None, "lower": None, "upper": None, "isFuture": False}
        )
    if series:
        series[-1]["forecast"] = series[-1]["actual"]
    band_accum = 0.0
    for i in range(horizon):
        seasonal = 1 + 0.18 * math.sin((i / 6) * math.pi)
        growth = 1 + 0.015 * i
        f = round(base * seasonal * growth)
        band = 0.06 + 0.022 * i
        band_accum += band
        series.append(
            {"month": _rolling_month(i), "actual": None, "forecast": f, "lower": round(f * (1 - band)), "upper": round(f * (1 + band)), "isFuture": True}
        )
    projected_units = sum(p["forecast"] for p in series if p["isFuture"])
    projected_sales = round(projected_units * weighted_price)
    confidence = max(0.5, 1 - band_accum / (horizon or 1) - 0.04)
    return {
        "horizonWeeks": horizon,
        "projectedUnits": projected_units,
        "projectedSalesUsd": projected_sales,
        "confidence": round(confidence, 3),
        "r2": None,
        "series": series,
        "seriesUnits": "index",
        "dataset": "",
        "method": "Catalogue velocity (no trained model on disk)",
        "trained": False,
    }


# -------------------------------------------------------------------------
# 4 · Virtual try-on — Phase 2 vision model (not connected)
# -------------------------------------------------------------------------
def try_on(product_id: str, color: str | None, size: str | None, subject_type: str | None):
    return {
        "status": "model_not_connected",
        "imageUrl": None,
        "message": (
            "Virtual try-on renders here once the Phase 2 vision model is connected to the "
            "FastAPI boundary."
        ),
    }
