"""H&M churn model from the 11-phase pipeline (ml/pipelines/churn_hm, Phase 11).

summary()          the saved results: test and later-month metrics, model comparison, monitoring
predict(customer)  P(buys again in the next 30 days) for one customer described by its purchase
                   history, through the SAVED preprocessing (log transforms, training medians and
                   scaling, one-hot vocabularies) and the saved model.

The model file is a pickle written by our own pipeline (trusted, local); its classes live in
ml/common/np_ml.py and ml/pipelines/common/algorithms.py, so ml/ is put on the import path.
"""

from __future__ import annotations

import json
import pickle
import sys
from functools import lru_cache
from pathlib import Path

ML = Path(__file__).resolve().parents[3] / "ml"
ART = ML / "pipelines" / "churn_hm" / "artifacts"
SUMMARY = ART / "churn_model.json"
MODEL = ART / "churn_model.pkl"
PRE = ART / "churn_preprocessing.json"


def summary() -> dict:
    if not SUMMARY.exists():
        return {"status": "unavailable"}
    return json.loads(SUMMARY.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _load():
    for p in (str(ML), str(ML / "pipelines" / "churn_hm")):
        if p not in sys.path:
            sys.path.insert(0, p)
    with open(MODEL, "rb") as f:
        m = pickle.load(f)
    return m, json.loads(PRE.read_text(encoding="utf-8"))


def predict(customer: dict) -> dict:
    if not MODEL.exists():
        return {"status": "unavailable"}
    m, pre = _load()  # first: puts ml/ on the import path
    import hm_lib  # noqa: PLC0415
    row = {k: (None if customer.get(k) in (None, "") else
               customer[k] if k in ("club_member_status", "fashion_news_frequency") else float(customer[k]))
           for k in hm_lib.BASE_NUMERIC + hm_lib.CATEGORICAL}
    row["customer_idx"] = -1
    filled = [k for k in hm_lib.BASE_NUMERIC if row[k] is None]
    for k in filled:  # blanks -> the training customers' median (raw scale)
        row[k] = pre["raw_medians"][k]
    if "age" in filled:
        row["age_missing"] = 1.0
    row = hm_lib.engineer(row)
    X = hm_lib.prepare([row], pre)
    p = float(m["model"].predict_proba(X)[0, 1])
    return {"p_buys_again": round(p, 4), "churn_risk": round(1 - p, 4),
            "prediction": "bought again" if p >= m["threshold"] else "churned",
            "threshold": m["threshold"], "model": m["algorithm"], "filled_with_median": filled}
