"""Shared helpers for Online Retail II phases 5 to 11."""

from __future__ import annotations

import numpy as np

from pipelines.common import algorithms as alg
from pipelines.common import metrics
from pipelines.common.metrics import log_loss_binary as log_loss  # noqa: F401  (the phases call L.log_loss)
from pipelines.common.report import fmt_hp  # noqa: F401  (the phases call L.fmt_hp)

LABELS = ["not back", "came back"]
TITLE = "Online Retail II customer repeat purchase"


def score(y, p, t) -> dict:
    """Binary metrics at threshold t on P(came back)."""
    return metrics.binary(y, p, t, LABELS)


def folds(n: int):
    """The same five cross-validation folds in every phase (seed 0)."""
    return np.array_split(np.random.default_rng(0).permutation(n), 5)


def cv_f1(name, hp, thr, Xtr, ytr, sw) -> list[float]:
    """5-fold cross-validated F1 of one configuration on the training customers."""
    fs, out = folds(len(ytr)), []
    for k in range(5):
        fit_i = np.concatenate([fs[j] for j in range(5) if j != k])
        m = alg.build(name, 2, **hp).fit(Xtr[fit_i], ytr[fit_i], sw[fit_i])
        out.append(score(ytr[fs[k]], m.predict_proba(Xtr[fs[k]])[:, 1], thr)["f1"])
    return out
