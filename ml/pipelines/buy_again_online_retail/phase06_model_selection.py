"""Online Retail II · Phase 6: Model Selection (steps 28 to 30).

 28  Algorithm Selection    the eight course algorithms
 29  Model Initialization   starting hyperparameters
 30  Baseline Model         the rules every model has to beat

Output: reports/phase06_model_selection.md, work/selection.pkl
Run: backend/.venv/Scripts/python.exe -I ml/pipelines/buy_again_online_retail/phase06_model_selection.py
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

import retail_lib as L  # noqa: E402
from pipelines.common import algorithms as alg  # noqa: E402
from pipelines.common.report import PhaseReport  # noqa: E402


def main() -> None:
    F = store.load(HERE, "features")
    S = store.load(HERE, "split")
    rows, va, yva = F["rows"], S["va"], S["yva"]
    rep = PhaseReport(HERE, 6, L.TITLE, "phase06_model_selection.py")

    rep.step(28)
    rep.text(f"Binary classification on tabular data ({S['Xtr'].shape[1]} columns, {len(S['ytr']):,} training "
             "customers). All eight course algorithms apply; Linear Regression is used as a linear probability model "
             "(least squares on the 0/1 label).")
    rep.table(["Algorithm", "How it works"], [(n, alg.DESCRIPTION[n]) for n in alg.NAMES])

    rep.step(29)
    hp0 = alg.defaults(len(S["ytr"]))
    for n in alg.NAMES:
        alg.build(n, 2, **hp0[n])
    rep.table(["Algorithm", "Starting hyperparameters"], [(n, L.fmt_hp(hp0[n])) for n in alg.NAMES])

    rep.step(30)
    base = {"Always 'not back' (majority)": np.zeros(len(yva))}
    if "purchases_last_90" in F["numeric"]:
        base["Rule: bought in the last 90 days → back"] = (np.array([rows[i]["purchases_last_90"] for i in va]) > 0).astype(float)
    base_m = {n: L.score(yva, p, 0.5) for n, p in base.items()}
    rep.table(["Baseline (validation)", "Accuracy", "Precision", "Recall", "F1 (came back)", "ROC-AUC"],
              [(n, m["accuracy"], m["precision"], m["recall"], m["f1"], m.get("roc_auc")) for n, m in base_m.items()])
    bar = max(m["f1"] for m in base_m.values())
    rep.text(f"The headline metric is **F1 of 'came back'**: the shop wants to find returning (and so also "
             f"non-returning) customers, not just be accurate on the larger class. A real model has to beat the "
             f"simple business rule, F1 **{bar:.3f}**.")
    store.save(HERE, "selection", {"hp0": hp0, "baselines": base_m, "bar": bar})
    rep.save("phase06_model_selection.md")


if __name__ == "__main__":
    main()
