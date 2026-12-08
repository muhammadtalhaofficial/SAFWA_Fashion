"""EDA building blocks (NumPy + standard library; pandas is blocked on this machine).

Columns are plain Python lists or NumPy arrays. "Missing" means None, NaN or a blank
string.
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np


def is_missing(v) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    return isinstance(v, str) and v.strip() == ""


def infer_type(values, sample: int = 5000) -> str:
    """Rough type of a raw column: integer, float, text (numeric-looking text counts as text)."""
    seen = [v for v in values[:sample] if not is_missing(v)]
    if not seen:
        return "empty"
    if all(isinstance(v, bool) for v in seen):
        return "boolean"
    if all(isinstance(v, int) and not isinstance(v, bool) for v in seen):
        return "integer"
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in seen):
        return "float"
    return "text"


def numeric_summary(values) -> dict:
    """count, missing, mean, median, mode, std, min, quartiles, max, skewness."""
    arr = np.array([float(v) for v in values if not is_missing(v)], dtype=float)
    n_missing = len(values) - arr.size
    if arr.size == 0:
        return {"count": 0, "missing": n_missing}
    vals, counts = np.unique(np.round(arr, 6), return_counts=True)
    mode = float(vals[counts.argmax()])
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    skew = float(((arr - arr.mean()) ** 3).mean() / (arr.std() ** 3)) if arr.std() > 0 else 0.0
    q1, med, q3 = np.percentile(arr, [25, 50, 75])
    return {"count": int(arr.size), "missing": int(n_missing), "mean": float(arr.mean()), "median": float(med),
            "mode": mode, "std": std, "min": float(arr.min()), "q1": float(q1), "q3": float(q3),
            "max": float(arr.max()), "skew": skew}


def categorical_summary(values, top: int = 5) -> dict:
    present = [str(v).strip() for v in values if not is_missing(v)]
    c = Counter(present)
    mode, mode_n = (c.most_common(1)[0] if c else (None, 0))
    return {"count": len(present), "missing": len(values) - len(present), "unique": len(c), "mode": mode,
            "mode_share": mode_n / len(present) if present else 0.0, "top": c.most_common(top)}


def missing_table(columns: dict) -> list[tuple]:
    """[(column, missing, share)] sorted by most missing."""
    n = max(len(v) for v in columns.values())
    rows = [(k, sum(1 for v in vals if is_missing(v))) for k, vals in columns.items()]
    return sorted(((k, m, m / n) for k, m in rows), key=lambda r: -r[1])


def iqr_bounds(arr, k: float = 1.5):
    arr = np.asarray([a for a in arr if a is not None and not (isinstance(a, float) and math.isnan(a))], dtype=float)
    q1, q3 = np.percentile(arr, [25, 75])
    lo, hi = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
    n_out = int(((arr < lo) | (arr > hi)).sum())
    return float(lo), float(hi), n_out, arr.size


def pearson_matrix(columns: dict) -> tuple[list[str], np.ndarray]:
    """Pairwise-complete Pearson correlation between numeric columns (None = missing)."""
    names = list(columns)
    mats = [np.array([np.nan if v is None else float(v) for v in columns[k]], dtype=float) for k in names]
    m = len(names)
    out = np.eye(m)
    for i in range(m):
        for j in range(i + 1, m):
            a, b = mats[i], mats[j]
            ok = ~(np.isnan(a) | np.isnan(b))
            if ok.sum() > 2 and a[ok].std() > 0 and b[ok].std() > 0:
                r = float(np.corrcoef(a[ok], b[ok])[0, 1])
            else:
                r = float("nan")
            out[i, j] = out[j, i] = r
    return names, out


def cramers_v(x, y) -> float:
    """Association between two categorical columns (0 = none, 1 = perfect)."""
    pairs = [(a, b) for a, b in zip(x, y) if not is_missing(a) and not is_missing(b)]
    if not pairs:
        return float("nan")
    xs = sorted({a for a, _ in pairs})
    ys = sorted({b for _, b in pairs})
    xi = {v: i for i, v in enumerate(xs)}
    yi = {v: i for i, v in enumerate(ys)}
    t = np.zeros((len(xs), len(ys)))
    for a, b in pairs:
        t[xi[a], yi[b]] += 1
    n = t.sum()
    exp = t.sum(1, keepdims=True) @ t.sum(0, keepdims=True) / n
    chi2 = float(((t - exp) ** 2 / np.where(exp == 0, 1, exp)).sum())
    k = min(t.shape) - 1
    return math.sqrt(chi2 / (n * k)) if k > 0 else 0.0
