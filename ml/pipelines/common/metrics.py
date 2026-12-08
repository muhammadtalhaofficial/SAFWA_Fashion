"""Step 38 (classification) and step 39 (regression) metrics, from scratch."""

from __future__ import annotations

import numpy as np


def confusion(y_true, y_pred, k: int) -> np.ndarray:
    cm = np.zeros((k, k), dtype=int)
    np.add.at(cm, (np.asarray(y_true, int), np.asarray(y_pred, int)), 1)
    return cm


def roc_curve(y_bin, score):
    """(fpr, tpr, auc) for a binary target; ties handled by grouping equal scores."""
    y = np.asarray(y_bin, dtype=int)
    s = np.asarray(score, dtype=float)
    order = np.argsort(-s, kind="mergesort")
    s, y = s[order], y[order]
    distinct = np.where(np.diff(s))[0]
    idx = np.r_[distinct, y.size - 1]
    tps = np.cumsum(y)[idx]
    fps = (idx + 1) - tps
    P, N = max(y.sum(), 1), max(y.size - y.sum(), 1)
    tpr = np.r_[0, tps / P]
    fpr = np.r_[0, fps / N]
    auc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
    return fpr.tolist(), tpr.tolist(), auc


def average_precision(y_bin, score) -> float:
    y = np.asarray(y_bin, dtype=int)
    order = np.argsort(-np.asarray(score, dtype=float), kind="mergesort")
    y = y[order]
    hits = np.cumsum(y)
    prec = hits / np.arange(1, y.size + 1)
    return float((prec * y).sum() / max(y.sum(), 1))


def classification(y_true, y_pred, proba=None, labels=None) -> dict:
    """Accuracy, precision, recall, F1 (per class, macro, weighted), confusion matrix,
    ROC-AUC (binary, or one-vs-rest macro for more than two classes)."""
    y_true = np.asarray(y_true, int)
    y_pred = np.asarray(y_pred, int)
    k = len(labels) if labels else int(max(y_true.max(), y_pred.max()) + 1)
    labels = labels or [str(i) for i in range(k)]
    cm = confusion(y_true, y_pred, k)
    support = cm.sum(axis=1)
    per = {}
    for i, lab in enumerate(labels):
        tp = cm[i, i]
        prec = tp / cm[:, i].sum() if cm[:, i].sum() else 0.0
        rec = tp / support[i] if support[i] else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per[lab] = {"precision": float(prec), "recall": float(rec), "f1": float(f1), "support": int(support[i])}
    w = support / max(support.sum(), 1)
    out = {
        "accuracy": float(np.trace(cm) / max(cm.sum(), 1)),
        "precision_macro": float(np.mean([p["precision"] for p in per.values()])),
        "recall_macro": float(np.mean([p["recall"] for p in per.values()])),
        "f1_macro": float(np.mean([p["f1"] for p in per.values()])),
        "f1_weighted": float(sum(p["f1"] * wi for p, wi in zip(per.values(), w))),
        "per_class": per,
        "confusion_matrix": cm.tolist(),
        "labels": labels,
    }
    if k == 2:
        out["precision"] = per[labels[1]]["precision"]
        out["recall"] = per[labels[1]]["recall"]
        out["f1"] = per[labels[1]]["f1"]
    if proba is not None:
        proba = np.asarray(proba, float)
        if proba.ndim == 1 or k == 2:
            pos = proba if proba.ndim == 1 else proba[:, 1]
            out["roc_auc"] = roc_curve(y_true == 1, pos)[2]
            out["average_precision"] = average_precision(y_true == 1, pos)
        else:
            aucs = [roc_curve(y_true == i, proba[:, i])[2] for i in range(k)]
            out["roc_auc"] = float(np.mean(aucs))
            out["roc_auc_per_class"] = {lab: a for lab, a in zip(labels, aucs)}
        p = proba if proba.ndim == 2 else np.c_[1 - proba, proba]
        out["log_loss"] = float(-np.log(np.clip(p[np.arange(len(y_true)), y_true], 1e-12, 1)).mean())
    return out


def regression(y, p) -> dict:
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    err = y - p
    mse = float((err ** 2).mean())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return {"mae": float(np.abs(err).mean()), "mse": mse, "rmse": float(np.sqrt(mse)),
            "r2": float(1 - (err ** 2).sum() / ss_tot) if ss_tot else 0.0,
            "wape": float(np.abs(err).sum() / max(np.abs(y).sum(), 1e-12))}


# --------------------------------------------------------------------- #
# Binary tasks (H&M churn, Online Retail buy-again)                       #
# --------------------------------------------------------------------- #
def binary(y, p, t, labels, with_ap: bool = False) -> dict:
    """Binary metrics at threshold t on p = P(positive class)."""
    m = classification(y, (p >= t).astype(int), np.c_[1 - p, p], labels)
    if with_ap:
        m["average_precision"] = average_precision(y == 1, p)
    return m


def log_loss_binary(y, p) -> float:
    return float(-np.mean(y * np.log(np.clip(p, 1e-12, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-12, 1))))


# --------------------------------------------------------------------- #
# Step 55 monitoring: Population Stability Index                          #
# --------------------------------------------------------------------- #
def psi_reference(values) -> dict:
    """Training-time bins for PSI: decile edges (rounded, so saved edges = used edges) and the share per bin."""
    v = np.asarray(values, dtype=float)
    edges = np.unique(np.quantile(v, np.linspace(0.1, 0.9, 9)).round(4))
    share = np.bincount(np.searchsorted(edges, v), minlength=len(edges) + 1) / len(v)
    return {"edges": edges.tolist(), "share": share.round(5).tolist()}


def psi(ref_edges, ref_share, values) -> float:
    """Population Stability Index of `values` against the training bins (blanks ignored)."""
    v = np.asarray([x for x in values if x is not None], dtype=float)
    counts = np.bincount(np.searchsorted(ref_edges, v), minlength=len(ref_share))
    cur = np.clip(counts / max(len(v), 1), 1e-4, None)
    ref = np.clip(np.asarray(ref_share), 1e-4, None)
    return float(((cur - ref) * np.log(cur / ref)).sum())
