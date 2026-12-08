"""Shared helpers for the H&M phases: read one customer table (one cutoff) as row dicts.

The customer tables are built from the CLEAN transactions by ml/data_cleaning/hm/step4_customer_features.py:
one row per customer with purchases before the cutoff; features use only the time before the
cutoff, the *_next_4w columns only the 30 days after it.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

CLEAN = Path(__file__).resolve().parents[2] / "datasets" / "cleaned" / "hm"
TABLES = {  # cutoff -> file (outcome window = the 30 days from the cutoff)
    "2020-07-25": CLEAN / "hm_customer_features_2020-07-25.csv",
    "2020-08-24": CLEAN / "hm_customer_features.csv",
    "2020-09-23": CLEAN / "hm_customer_features_2020-09-23.csv",  # last day of the data: no outcome yet, scored in Phase 11
}
TODAY = "2020-09-23"
LABEL = "bought_next_4w"
OUTCOME = ["bought_next_4w", "visits_next_4w", "spend_next_4w"]  # never features
BASE_NUMERIC = ["age", "age_missing", "club_active", "fashion_news", "active_flag", "recency_days", "tenure_days",
                "visits", "units", "spend", "avg_units_per_visit", "avg_price", "online_share", "visits_last_8w",
                "spend_last_8w"]
ENGINEERED = {
    "visits_per_month": "visits / months of tenure (how often they shop)",
    "recent_visit_share": "visits_last_8w / visits (is activity rising or fading)",
    "spend_per_visit": "spend / visits",
    "one_timer": "1 if the customer bought on a single day only",
    "days_since_per_gap": "recency_days / average gap between visits (late compared with their own rhythm?)",
}
CATEGORICAL = ["club_member_status", "fashion_news_frequency"]


def read_profiles() -> dict:
    out = {}
    with open(CLEAN / "hm_customers_clean.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            out[int(r["customer_idx"])] = (r["club_member_status"], r["fashion_news_frequency"])
    return out


def read_table(cutoff: str, keep=None) -> list[dict]:
    """All rows of one customer table (or only customer_idx in `keep`)."""
    return [r for chunk in iter_table(cutoff, keep) for r in chunk]


def iter_table(cutoff: str, keep=None, chunk: int = 200_000):
    """The same rows in chunks, so a full table (1.37 M customers) never sits in memory as dicts."""
    rows = []
    with open(TABLES[cutoff], encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        for r in rd:
            idx = int(r["customer_idx"])
            if keep is not None and idx not in keep:
                continue
            d = {k: float(r[k]) for k in BASE_NUMERIC + OUTCOME}
            d["customer_idx"] = idx
            rows.append(d)
            if len(rows) == chunk:
                yield rows
                rows = []
    if rows:
        yield rows


def label_of(cutoff: str) -> np.ndarray:
    with open(TABLES[cutoff], encoding="utf-8", newline="") as f:
        rd = csv.reader(f)
        h = next(rd)
        i, j = h.index("customer_idx"), h.index(LABEL)
        return np.array([(int(r[i]), int(r[j])) for r in rd])


def engineer(r: dict, profiles: dict | None = None) -> dict:
    v = max(r["visits"], 1.0)
    months = max(r["tenure_days"] / 30.0, 1.0)
    r["visits_per_month"] = v / months
    r["recent_visit_share"] = r["visits_last_8w"] / v
    r["spend_per_visit"] = r["spend"] / v
    r["one_timer"] = 1.0 if r["visits"] <= 1 else 0.0
    gap = (r["tenure_days"] - r["recency_days"]) / (v - 1) if v > 1 else None
    r["days_since_per_gap"] = r["recency_days"] / max(gap, 1.0) if gap is not None else None
    if profiles is not None:
        r["club_member_status"], r["fashion_news_frequency"] = profiles.get(r["customer_idx"], (None, None))
    return r


def slog(x):
    return None if x is None else math.log1p(max(x, 0.0))


LABELS = ["churned", "bought again"]


def score(y, p, t) -> dict:
    """Binary metrics at threshold t on P(bought again), plus average precision."""
    from pipelines.common import metrics
    return metrics.binary(y, p, t, LABELS, with_ap=True)


def log_loss(y, p) -> float:
    from pipelines.common import metrics
    return metrics.log_loss_binary(y, p)


def fmt_hp(hp: dict) -> str:
    from pipelines.common import report
    return report.fmt_hp(hp)


def prepare(rows: list[dict], pre: dict) -> np.ndarray:
    """Engineered rows -> model matrix with the SAVED preprocessing (logs, medians, scaling, one-hot)."""
    from common.np_ml import transform
    out = []
    for r in rows:
        r = dict(r)
        for k in pre["skewed"]:
            r[k] = slog(r.get(k))
        for k in pre["params"]["numeric_order"] + pre["params"]["categorical_order"]:
            r.setdefault(k, None)
        out.append(r)
    return transform(out, pre["params"])
