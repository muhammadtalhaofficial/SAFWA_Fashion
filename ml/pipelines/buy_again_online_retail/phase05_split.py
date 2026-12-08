"""Online Retail II · Phase 5: Data Splitting (steps 25 to 27).

 25  Training Set     70% of customers
 26  Validation Set   15%: thresholds, model choice, hyperparameters
 27  Testing Set      15%: locked until Phase 10

Stratified by the label, seed 42 (the same split Phase 4 used to learn its statistics).
Output: reports/phase05_split.md, work/split.pkl
Run: backend/.venv/Scripts/python.exe -I ml/pipelines/buy_again_online_retail/phase05_split.py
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
from pipelines.common.report import PhaseReport  # noqa: E402


def main() -> None:
    F = store.load(HERE, "features")
    rep = PhaseReport(HERE, 5, L.TITLE, "phase05_split.py")
    X, y = F["X"], F["y"]
    tr, va, te = F["split_idx"]

    rep.step(25)
    rep.table(["Set", "Customers", "Share", "Came back"],
              [(n, len(i), f"{100 * len(i) / len(y):.1f}%", f"{100 * y[i].mean():.1f}%")
               for n, i in [("Training", tr), ("Validation", va), ("Test", te)]])
    rep.text("70% of customers train the models, 15% (validation) are used to compare models, tune thresholds and "
             "hyperparameters, and 15% (test) are kept locked until Phase 10.")
    rep.step(26)
    rep.text("Validation set: used in Phases 7 to 9 for every choice (threshold, model, hyperparameters).")
    rep.step(27)
    rep.text("Test set: scored once, in Phase 10. Each customer is in exactly one set, so no customer's history "
             "is seen in training and then 'predicted' in testing. The split is **stratified**: each set has the "
             "same share of returning customers (table above).")
    overlap = len(set(tr) & set(va)) + len(set(tr) & set(te)) + len(set(va) & set(te))
    rep.table(["Check", "Result"], [("Customers in two sets", overlap),
                                    ("Every customer in exactly one set", "yes" if len(tr) + len(va) + len(te) == len(y) else "NO")])
    assert overlap == 0
    cw = np.array(F["class_weights"])
    store.save(HERE, "split", {"Xtr": X[tr], "Xva": X[va], "Xte": X[te], "ytr": y[tr], "yva": y[va], "yte": y[te],
                               "tr": tr, "va": va, "te": te, "sw": cw[y[tr]]})
    rep.save("phase05_split.md")


if __name__ == "__main__":
    main()
