"""Admin analytics served from the trained artifacts (NumPy + stdlib only).

Sentiment  -> ml/models/review_sentiment/artifacts/sentiment_nb.json (Multinomial NB)
Sales      -> ml/analytics/sales_summary/artifacts/sales.json (aggregation)

Each endpoint degrades gracefully (status: unavailable) until its artifact exists.
"""

from __future__ import annotations

import json
import math
import sys
from functools import lru_cache
from pathlib import Path

_ML = Path(__file__).resolve().parents[3] / "ml"
_SENTIMENT = _ML / "models" / "review_sentiment" / "artifacts" / "sentiment_nb.json"
_SALES = _ML / "analytics" / "sales_summary" / "artifacts" / "sales.json"
_GEOGRAPHY = _ML / "analytics" / "sales_by_country" / "artifacts" / "geography.json"

# The sentiment model's own feature code, so live reviews are turned into features exactly as in training.
_SENTIMENT_CODE = str(_ML / "models" / "review_sentiment")
if _SENTIMENT_CODE not in sys.path:
    sys.path.insert(0, _SENTIMENT_CODE)
from text_features import features as _sentiment_features  # noqa: E402


def _load(path: Path):
    try:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        pass
    return None


def sentiment_summary():
    """Sentiment distribution, metrics and top issues — WITHOUT the heavy model."""
    d = _load(_SENTIMENT)
    if not d:
        return {"status": "unavailable"}
    return {
        "status": "ok",
        "model": d.get("model"),
        "dataset": d.get("dataset"),
        "reviews": d.get("reviews"),
        "metrics": d.get("metrics"),
        "comparison": d.get("comparison"),
        "features": d.get("features"),
        "distribution": d.get("sentiment_distribution"),
        "counts": d.get("sentiment_counts"),
        "top_issues": d.get("top_issues"),
        "top_negative_words": d.get("top_negative_words"),
        "negative_reviews": d.get("negative_reviews"),
        "note": d.get("note"),
        "trained": True,
    }


@lru_cache(maxsize=1)
def _sentiment_model():
    d = _load(_SENTIMENT)
    if not d or "vocab" not in d or "class_bias" not in d:
        return None
    return {
        "classes": d["classes"],
        "vindex": {w: i for i, w in enumerate(d["vocab"])},
        "bias": d["class_bias"],  # learned on validation for macro F1 (train.py)
        "log_like": d["log_like"],  # list[class][feature]
    }


def predict_sentiment(text: str):
    """Same scoring as train.py: sum of the text's feature log-likelihoods + the class bias."""
    m = _sentiment_model()
    if not m:
        return {"status": "unavailable"}
    k = len(m["classes"])
    score = list(m["bias"])
    for t in _sentiment_features(text):
        j = m["vindex"].get(t)
        if j is None:
            continue
        for c in range(k):
            score[c] += m["log_like"][c][j]
    # softmax over the scores for display probabilities
    mx = max(score)
    exps = [math.exp(s - mx) for s in score]
    tot = sum(exps) or 1.0
    probs = {m["classes"][c]: round(exps[c] / tot, 4) for c in range(k)}
    label = m["classes"][max(range(k), key=lambda c: score[c])]
    return {"status": "ok", "label": label, "probabilities": probs, "trained": True}


def sales():
    d = _load(_SALES)
    if not d:
        return {"status": "unavailable"}
    d["status"] = "ok"
    return d


def geography():
    d = _load(_GEOGRAPHY)
    if not d:
        return {"status": "unavailable"}
    d["status"] = "ok"
    return d
