"""H&M · Phase 6: Model Selection (steps 28 to 30).

 28  Algorithm Selection    the eight course algorithms and why each applies
 29  Model Initialization   starting hyperparameters
 30  Baseline Model         simple rules every model has to beat

Output: reports/phase06_model_selection.md, work/selection.pkl
Run: backend/.venv/Scripts/python.exe -I ml/pipelines/churn_hm/phase06_model_selection.py
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from pipelines.common import store  # noqa: E402

store.setup()
import numpy as np  # noqa: E402

import hm_lib as H  # noqa: E402
from pipelines.common import algorithms as alg  # noqa: E402
from pipelines.common.report import PhaseReport  # noqa: E402

WHY = {
    "Linear Regression": "fast linear benchmark; least squares on the 0/1 label (linear probability model)",
    "Logistic Regression": "the standard model for a yes/no outcome; gives probabilities, coefficients are readable",
    "Gradient Descent": "the same logistic model trained by plain gradient descent, to show the optimiser at work",
    "SVM": "maximum-margin linear separator; robust when classes overlap",
    "KNN": "customers who behave alike churn alike; no training, but slow to predict",
    "Decision Tree": "readable if-then rules such as 'no purchase in 8 weeks and one-time buyer'",
    "Random Forest": "many decorrelated trees: lower variance than one tree",
    "Gradient Boosting": "usually the strongest on tabular data; captures interactions (recency × frequency)",
}


def rfm_score(rows, idx):
    """Classic RFM: quintile of recency (reversed), frequency and spend, summed (3 to 15)."""
    out = np.zeros(len(idx))
    for k, sign in (("recency_days", -1), ("visits", 1), ("spend", 1)):
        v = sign * np.array([rows[i][k] for i in idx], dtype=float)
        edges = np.quantile(v, [0.2, 0.4, 0.6, 0.8])
        out += np.searchsorted(edges, v, side="right") + 1
    return out


def main() -> None:
    F = store.load(HERE, "features")
    S = store.load(HERE, "split")
    rows, va = F["rows"], S["va"]
    yva = S["yva"]
    rep = PhaseReport(HERE, 6, "H&M customer churn", "phase06_model_selection.py")

    rep.step(28)
    rep.text(f"Binary classification on tabular data: {S['Xtr'].shape[1]} numeric inputs, {len(S['ytr']):,} training "
             "customers. All eight course algorithms apply:")
    rep.table(["Algorithm", "How it works", "Why it fits churn"], [(n, alg.DESCRIPTION[n], WHY[n]) for n in alg.NAMES])

    rep.step(29)
    hp0 = alg.defaults(len(S["ytr"]))
    hp0["KNN"]["n_prototypes"] = 8000
    for n in alg.NAMES:
        alg.build(n, 2, **hp0[n])
    rep.table(["Algorithm", "Starting hyperparameters"], [(n, H.fmt_hp(hp0[n])) for n in alg.NAMES])
    rep.text("Starting values are common defaults scaled to the data size (minimum leaf size grows with the number of "
             "rows; KNN compares against 8,000 stored training customers to keep prediction time reasonable). They "
             "are tuned in Phase 9.")

    rep.step(30)
    recent = np.array([rows[i]["visits_last_8w"] for i in va])
    rec = np.array([rows[i]["recency_days"] for i in va])
    rfm = rfm_score(rows, va)
    base = {
        "Always 'churned' (majority class)": (np.zeros(len(va)), 0.5),
        "Rule: bought in the last 8 weeks → buys again": ((recent > 0).astype(float), 0.5),
        "Rule: last purchase within 30 days → buys again": ((rec <= 30).astype(float), 0.5),
        "RFM score (3-15), best cut-off": ((rfm - 3) / 12, None),
    }
    base_m = {}
    for n, (p, t) in base.items():
        t = t if t is not None else alg.tune_threshold(yva, p)
        base_m[n] = H.score(yva, p, t)
        base_m[n]["threshold"] = t
    rep.table(["Baseline (validation)", "Accuracy", "Precision", "Recall", "F1 (bought again)", "ROC-AUC"],
              [(n, m["accuracy"], m["precision"], m["recall"], m["f1"], m["roc_auc"]) for n, m in base_m.items()])
    best = max(base_m, key=lambda n: base_m[n]["f1"])
    rep.text("The majority rule shows why accuracy is the wrong headline: it is 83% 'accurate' and finds nobody. "
             "The headline metric is **F1 of 'bought again'** (balance of finding returning customers and being right "
             "about them), with **ROC-AUC** (ranking quality) as the second. RFM scoring is what retailers use without "
             f"machine learning; the best baseline is **{best}** (F1 {base_m[best]['f1']:.3f}, ROC-AUC "
             f"{base_m[best]['roc_auc']:.3f}). Every model must beat it to be worth deploying.")
    store.save(HERE, "selection", {"hp0": hp0, "baselines": base_m, "best_baseline": best})
    rep.save("phase06_model_selection.md")


if __name__ == "__main__":
    main()
