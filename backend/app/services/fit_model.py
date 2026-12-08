"""The size-fit model from the 11-phase RentTheRunway pipeline (Phase 11): P(small / fit / large).

predict(payload) takes the shopper's raw answers (weight, height, bust, size, ...), builds the
same features the pipeline trained on, scales them with the SAVED preprocessing, and runs the
SAVED model, whichever algorithm Phase 9 selected (today Gradient Boosting).

Files, all in ml/pipelines/size_fit_renttherunway/artifacts/:
  best_model.pkl      the fitted model, its decision weights and class names (Phase 11, step 50)
  preprocessing.json  medians, means, stds, one-hot vocabularies, size stats, label merges (step 51)
  comparison.json     test metrics of every algorithm and which one is active (step 52)

The pickle is written by our own pipeline (trusted, local). Its classes live in ml/common/np_ml.py
and ml/pipelines/size_fit_renttherunway/models.py, so those folders are put on the import path.
"""

from __future__ import annotations

import json
import pickle
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

ML = Path(__file__).resolve().parents[3] / "ml"
PIPELINE = ML / "pipelines" / "size_fit_renttherunway"
ART = PIPELINE / "artifacts"
MODEL = ART / "best_model.pkl"
PRE = ART / "preprocessing.json"
COMPARISON = ART / "comparison.json"

OTHER = "__other__"

for _p in (str(ML), str(PIPELINE)):  # ml/ is needed anyway to unpickle the model
    if _p not in sys.path:
        sys.path.insert(0, _p)
# The training cleaning's own rules, so a shopper's answers are treated exactly like the training data:
# plausible ranges (outside -> blank -> training median), cup order, and the per-size deviation metrics.
from common.fit_data import BOUNDS, CUP_ORDINAL, DEVIATION_BASE  # noqa: E402


def _bound(col: str, value):
    if value is None:
        return None
    lo, hi = BOUNDS[col]
    return value if lo <= value <= hi else None


@lru_cache(maxsize=1)
def _load():
    if not (MODEL.exists() and PRE.exists() and COMPARISON.exists()):
        return None
    with open(MODEL, "rb") as f:
        saved = pickle.load(f)
    pre = json.loads(PRE.read_text(encoding="utf-8"))
    comp = json.loads(COMPARISON.read_text(encoding="utf-8"))
    return saved, pre, comp


def is_ready() -> bool:
    return _load() is not None


def _engineer(payload: dict, size_stats: dict | None = None, label_maps: dict | None = None) -> dict:
    """Build the feature row exactly as ml/common/fit_data.clean does for one record.

    Values outside the training data's plausible ranges are blanked, as in cleaning.
    When `size_stats` (the model's train-only per-size means) is supplied, also fills
    the per-size deviation features dev_<metric> = metric - typical-for-its-size.
    When `label_maps` (the cleaning phase's spelling merges, e.g. "pants" -> "pant")
    is supplied, the same merges are applied so the input matches the training labels."""
    maps = label_maps or {}

    def norm(key):
        v = (payload.get(key) or "").strip().lower() or None
        return maps.get(key, {}).get(v, v) if v else None

    w = _bound("weight_lbs", payload.get("weight_lbs"))
    h = _bound("height_in", payload.get("height_in"))
    size = _bound("size", payload.get("size"))
    band = _bound("bust_band", payload.get("bust_band"))
    bmi = _bound("bmi", 703.0 * w / (h * h)) if (w and h) else None
    cup = norm("bust_cup")
    cup_num = CUP_ORDINAL.get(cup) if cup else None

    def mul(a, b):
        return a * b if (a is not None and b is not None) else None

    row = {
        "weight_lbs": w,
        "height_in": h,
        "bmi": bmi,
        "age": _bound("age", payload.get("age")),
        "size": size,
        "bust_band": band,
        "size_sq": (size * size if size is not None else None),
        "size_x_weight": mul(size, w),
        "size_x_bmi": mul(size, bmi),
        "size_x_bust": mul(size, band),
        "cup_num": cup_num,
        "bust_vol": mul(band, cup_num),
        "size_x_cup": mul(size, cup_num),
        "bust_cup": cup,
        "body_type": norm("body_type"),
        "category": norm("category"),
        "rented_for": norm("rented_for"),
    }
    for m in DEVIATION_BASE:
        row[f"dev_{m}"] = None
    if size_stats and size is not None:
        sk = str(int(round(size)))
        glob = size_stats.get("_global", {})
        for m in DEVIATION_BASE:
            v = row.get(m)
            if v is None:
                continue
            mu = size_stats.get(m, {}).get(sk)
            if mu is None:
                mu = glob.get(m)
            if mu is not None:
                row[f"dev_{m}"] = v - mu
    return row


def _transform(row: dict, pp: dict) -> np.ndarray:
    cols = []
    for feat in pp["numeric_order"]:
        p = pp["numeric"][feat]
        v = row.get(feat)
        v = p["median"] if v is None else v
        cols.append((v - p["mean"]) / p["std"])
    for feat in pp["categorical_order"]:
        vocab = pp["categorical"][feat]
        onehot = [0.0] * len(vocab)
        val = row.get(feat)
        val = OTHER if val is None else val
        idx = vocab.index(val) if val in vocab else vocab.index(OTHER)
        onehot[idx] = 1.0
        cols.extend(onehot)
    return np.array(cols, dtype=float)


def apply_decision_weights(proba, weights) -> np.ndarray:
    """Prior-adjust the probabilities with the validation-tuned per-class decision weights.
    Multiplying by the weights and renormalising gives probabilities whose argmax IS the tuned
    decision, so the numbers shown stay consistent with the predicted label."""
    adj = np.asarray(proba, dtype=float) * np.asarray(weights, dtype=float)
    return adj / (adj.sum() or 1.0)


def predict(payload: dict) -> dict:
    loaded = _load()
    if loaded is None:
        return {"status": "model_not_connected"}
    saved, pre, comp = loaded

    row = _engineer(payload, pre["size_stats"], pre["label_maps"])
    x = _transform(row, pre["preprocessor"])
    proba = saved["model"].predict_proba(x[None, :])[0]
    classes = saved["classes"]
    adj = apply_decision_weights(proba, saved["decision_weights"])
    top = classes[int(adj.argmax())]  # decided before rounding, exactly as the pipeline decides
    probs = {c: round(float(adj[i]), 4) for i, c in enumerate(classes)}

    test = comp[comp["active_model"]]
    hp = ", ".join(f"{k}={v}" for k, v in saved["hyperparameters"].items())
    return {
        "status": "ok",
        "fit": top,
        "probabilities": probs,
        "confidence": probs[top],
        "trained": True,
        "method": f"{saved['algorithm'].lower()} ({hp})",
        "model": saved["algorithm"],
        "model_metrics": {
            "accuracy": test["accuracy"],
            "balanced_accuracy": test["balanced_accuracy"],
            "macro_f1": test["macro_f1"],
            "trained_on_rows": comp["rows_used"],
            "dataset": comp["dataset"],
        },
    }

