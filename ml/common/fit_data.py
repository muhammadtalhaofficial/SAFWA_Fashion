"""Load and clean the RentTheRunway clothing-fit dataset (stdlib + numpy only).

pandas and scikit-learn can't be used in this environment (Windows Application
Control blocks their compiled DLLs), so this module uses only the standard
library. Target: `fit` in {small, fit, large}.

Post-hoc fields (rating, review text/summary, review date) and identifiers
(user_id, item_id) are excluded to prevent leakage — the model decides fit from
body + garment attributes available at recommend time.
"""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path

# Ordinal bust-cup encoding (volume order). Unknowns -> None (median-imputed).
CUP_ORDINAL = {
    "aa": 0, "a": 1, "b": 2, "c": 3, "d": 4, "dd": 5, "e": 5, "ddd": 6, "f": 6,
    "dddd": 7, "g": 7, "h": 8, "i": 9, "j": 10,
}

# Per-size body-deviation features: how far a body is from the TYPICAL body for the
# size it chose (fit stats on TRAIN only). A direct encoding of body/size mismatch.
DEVIATION_BASE = ["weight_lbs", "bmi", "bust_band", "cup_num"]
DEVIATION_FEATURES = [f"dev_{m}" for m in DEVIATION_BASE]

NUMERIC_FEATURES = [
    "weight_lbs", "height_in", "bmi", "age", "size", "bust_band",
    # Interaction terms: fit is driven by body/size *mismatch*, which a linear
    # model can only see through these products.
    "size_sq", "size_x_weight", "size_x_bmi", "size_x_bust",
    # Bust from ordinal cup: volume (band x cup) and its interaction with size.
    "cup_num", "bust_vol", "size_x_cup",
    # Per-size deviation features (train-only stats; added by apply_deviations).
    *DEVIATION_FEATURES,
]
CATEGORICAL_FEATURES = ["body_type", "category", "rented_for", "bust_cup"]
TARGET = "fit"
CLASSES = ["small", "fit", "large"]

DATA_CANDIDATES = [
    "ml/datasets/raw/Clothing Fit Dataset for Size Recommendation/renttherunway_final_data.json/renttherunway_final_data.json",
    "ml/datasets/raw/Clothing Fit Dataset for Size Recommendation/renttherunway_final_data.json",
    "ml/datasets/raw/renttherunway_final_data.json.gz",
    "ml/datasets/raw/renttherunway_final_data.json",
]

BOUNDS = {
    "weight_lbs": (70, 400),
    "height_in": (48, 84),
    "bmi": (12, 60),
    "age": (12, 99),
    "size": (0, 58),
    "bust_band": (26, 50),
}

_HEIGHT_RE = re.compile(r"(\d+)\s*'\s*(\d+)")
_BUST_RE = re.compile(r"(\d+)\s*([a-zA-Z/+]+)")


def resolve_data_path(explicit: str | None = None) -> Path:
    if explicit:
        p = Path(explicit)
        if p.exists():
            return p
        raise FileNotFoundError(explicit)
    for cand in DATA_CANDIDATES:
        p = Path(cand)
        if p.exists():
            return p
    raise FileNotFoundError(
        "RentTheRunway data not found. Place renttherunway_final_data.json(.gz) under "
        "ml/datasets/raw/ or the Kaggle 'Clothing Fit Dataset for Size Recommendation' folder."
    )


def load_raw(path: str | Path | None = None) -> list[dict]:
    p = resolve_data_path(str(path) if path else None)
    opener = gzip.open if p.suffix == ".gz" else open
    records = []
    with opener(p, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _parse_weight(v):
    if not isinstance(v, str):
        return None
    m = re.search(r"(\d+(?:\.\d+)?)", v)
    return float(m.group(1)) if m else None


def _parse_height(v):
    if not isinstance(v, str):
        return None
    m = _HEIGHT_RE.search(v)
    return int(m.group(1)) * 12 + int(m.group(2)) if m else None


def _parse_bust(v):
    if not isinstance(v, str):
        return (None, None)
    m = _BUST_RE.search(v.strip())
    if not m:
        return (None, None)
    return (float(m.group(1)), m.group(2).lower())


def _cat(v):
    return v.strip().lower() if isinstance(v, str) else None


def _mul(a, b):
    return a * b if (a is not None and b is not None) else None


def _bound(col, value):
    if value is None:
        return None
    lo, hi = BOUNDS[col]
    return value if lo <= value <= hi else None


def clean(raw: list[dict]) -> list[dict]:
    """Parse + clean into typed feature rows. Drops dup rows and missing targets."""
    rows = []
    seen = set()
    for r in raw:
        fit = _cat(r.get("fit"))
        if fit not in CLASSES:
            continue
        band, cup = _parse_bust(r.get("bust size"))
        weight = _bound("weight_lbs", _parse_weight(r.get("weight")))
        height = _bound("height_in", _parse_height(r.get("height")))
        bmi = _bound("bmi", 703.0 * weight / (height * height)) if (weight and height) else None
        age = _bound("age", _num(r.get("age")))
        size = _bound("size", _num(r.get("size")))
        bust_band = _bound("bust_band", band)
        cup_num = CUP_ORDINAL.get(cup) if cup else None
        row = {
            "weight_lbs": weight,
            "height_in": height,
            "bmi": bmi,
            "age": age,
            "size": size,
            "bust_band": bust_band,
            "size_sq": (size * size if size is not None else None),
            "size_x_weight": _mul(size, weight),
            "size_x_bmi": _mul(size, bmi),
            "size_x_bust": _mul(size, bust_band),
            "cup_num": cup_num,
            "bust_vol": _mul(bust_band, cup_num),
            "size_x_cup": _mul(size, cup_num),
            "bust_cup": cup,
            "body_type": _cat(r.get("body type")),
            "category": _cat(r.get("category")),
            "rented_for": _cat(r.get("rented for")),
            TARGET: fit,
        }
        # Deviation features are filled later by apply_deviations (train-only stats).
        for _devf in DEVIATION_FEATURES:
            row[_devf] = None
        key = tuple(row[k] for k in NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET])
        if key in seen:
            continue
        seen.add(key)
        rows.append(row)
    return rows


def fit_size_stats(rows: list[dict], train_idx) -> dict:
    """Mean of each body metric PER chosen size, computed on TRAIN rows only.

    Returns {metric: {size_str: mean}, "_global": {metric: mean}} — JSON-serialisable
    (size keys are strings) so it can be stored in the model artifact and reused for
    leakage-free deviation features at inference time."""
    sums, cnts, gsum, gcnt = {}, {}, {}, {}
    for i in train_idx:
        r = rows[int(i)]
        s = r.get("size")
        sk = str(int(round(s))) if s is not None else None
        for m in DEVIATION_BASE:
            v = r.get(m)
            if v is None:
                continue
            gsum[m] = gsum.get(m, 0.0) + v
            gcnt[m] = gcnt.get(m, 0) + 1
            if sk is None:
                continue
            sums[(m, sk)] = sums.get((m, sk), 0.0) + v
            cnts[(m, sk)] = cnts.get((m, sk), 0) + 1
    stats: dict = {m: {} for m in DEVIATION_BASE}
    for (m, sk), tot in sums.items():
        stats[m][sk] = tot / cnts[(m, sk)]
    stats["_global"] = {m: (gsum[m] / gcnt[m]) for m in DEVIATION_BASE if gcnt.get(m)}
    return stats


def apply_deviations(rows: list[dict], size_stats: dict) -> list[dict]:
    """Fill dev_<metric> on every row = metric - typical-for-its-size (train mean),
    falling back to the global train mean when a size is unseen. In place."""
    glob = size_stats.get("_global", {})
    for r in rows:
        s = r.get("size")
        sk = str(int(round(s))) if s is not None else None
        for m in DEVIATION_BASE:
            v = r.get(m)
            if v is None or sk is None:
                r[f"dev_{m}"] = None
                continue
            mu = size_stats.get(m, {}).get(sk)
            if mu is None:
                mu = glob.get(m)
            r[f"dev_{m}"] = (v - mu) if mu is not None else None
    return rows
