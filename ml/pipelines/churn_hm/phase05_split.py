"""H&M · Phase 5: Data Splitting (steps 25 to 27).

 25  Training Set     70% of the sampled customers
 26  Validation Set   15%: every choice (threshold, model, hyperparameters)
 27  Testing Set      15%: locked until Phase 10

Stratified by the label, seed 42 (the same split Phase 4 used to learn its statistics).
Output: reports/phase05_split.md, work/split.pkl
Run: backend/.venv/Scripts/python.exe -I ml/pipelines/churn_hm/phase05_split.py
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

from pipelines.common.report import PhaseReport  # noqa: E402


def main() -> None:
    F = store.load(HERE, "features")
    rep = PhaseReport(HERE, 5, "H&M customer churn", "phase05_split.py")
    X, y, rows = F["X"], F["y"], F["rows"]
    tr, va, te = F["split_idx"]
    sets = [("Training", tr), ("Validation", va), ("Test", te)]

    def describe(i):
        rec = np.array([rows[j]["recency_days"] for j in i])
        return (len(i), f"{100 * len(i) / len(y):.1f}%", f"{100 * y[i].mean():.2f}%", f"{np.median(rec):.0f}")

    rep.step(25)
    rep.table(["Set", "Customers", "Share", "Bought again", "Median days since last purchase"],
              [(n, *describe(i)) for n, i in sets])
    rep.text(f"{len(tr):,} customers train the models. The split is **stratified**: each set keeps the same share "
             "of customers who bought again, so a lucky or unlucky set cannot distort the scores. The other columns "
             "show the sets are alike in behaviour too.")
    rep.step(26)
    rep.text(f"{len(va):,} validation customers are used in Phases 7 to 9 to pick the decision threshold, compare "
             "the eight algorithms and tune hyperparameters. With about "
             f"{int(y[va].sum()):,} positives, one customer moves F1 by less than 0.0001, so validation differences "
             "are meaningful (unlike the small datasets, where cross-validation decides).")
    rep.step(27)
    rep.text(f"{len(te):,} test customers are scored **once**, in Phase 10, after every choice is final. Phase 10 "
             "also tests on a later month (cutoff 2020-08-24) that no phase has looked at.")
    overlap = len(set(tr) & set(va)) + len(set(tr) & set(te)) + len(set(va) & set(te))
    ids = [rows[i]["customer_idx"] for i in range(len(rows))]
    rep.table(["Check", "Result"], [("Customers in two sets", overlap),
                                    ("Every customer in exactly one set", "yes" if len(tr) + len(va) + len(te) == len(y) else "NO"),
                                    ("Duplicate customers in the sample", len(ids) - len(set(ids)))])
    assert overlap == 0
    store.save(HERE, "split", {"Xtr": X[tr], "Xva": X[va], "Xte": X[te], "ytr": y[tr], "yva": y[va], "yte": y[te],
                               "tr": tr, "va": va, "te": te, "class_weights": F["class_weights"]})
    rep.save("phase05_split.md")


if __name__ == "__main__":
    main()
