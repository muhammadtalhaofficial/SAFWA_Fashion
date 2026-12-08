"""RentTheRunway · Phase 5: Splitting the Dataset (steps 25 to 27).

 25  Training Set    70%: the models learn from these rows only
 26  Validation Set  15%: used to tune and compare models
 27  Testing Set     15%: locked away until Phase 10, scored once

Stratified: each split keeps the same share of small / fit / large. The preprocessing
fitted in Phase 4 (on the training rows) is applied unchanged to all three.

Output: reports/phase05_split.md, work/split.pkl
Run: backend/.venv/Scripts/python.exe -I ml/pipelines/size_fit_renttherunway/phase05_split.py
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from pipelines.common import store  # noqa: E402

store.setup()
import numpy as np  # noqa: E402

from common.np_ml import LABELS, stratified_split, transform  # noqa: E402
from pipelines.common import charts  # noqa: E402
from pipelines.common.report import PhaseReport  # noqa: E402


def main() -> None:
    f = store.load(HERE, "features")
    rep = PhaseReport(HERE, 5, "RentTheRunway clothing fit", "phase05_split.py")
    y = f["y"]
    tr, va, te = stratified_split(y, f["split"], seed=f["seed"])
    X = transform(f["rows"], f["params"])
    n = len(y)

    def dist(idx):
        c = np.bincount(y[idx], minlength=3)
        return [f"{100 * c[i] / len(idx):.1f}%" for i in range(3)]

    for step, name, idx, use in [(25, "Training", tr, "fit model parameters; also the only rows Phase 4 learned from"),
                                 (26, "Validation", va, "compare algorithms, tune hyperparameters and decision thresholds"),
                                 (27, "Testing", te, "untouched until Phase 10; one final, honest score")]:
        rep.step(step)
        rep.table(["Rows", "Share of data", "small", "fit", "large", "Used for"],
                  [(len(idx), f"{100 * len(idx) / n:.1f}%", *dist(idx), use)])
    rep.section("Checks", after_step=27)
    overlap = len(set(tr) & set(va)) + len(set(tr) & set(te)) + len(set(va) & set(te))
    rep.bullets([f"Splits are disjoint: {overlap} rows shared.",
                 f"Every one of the {n:,} clean rows is in exactly one split: {len(tr) + len(va) + len(te) == n}.",
                 f"Stratified by class with a fixed seed ({f['seed']}), so the split is the same on every run.",
                 f"Feature matrix: {X.shape[0]:,} rows × {X.shape[1]} columns; no blanks left: {bool(np.isfinite(X).all())}.",
                 "Phase 3 removed rows identical on every input, so no example appears in two splits."])
    charts.bars(["train", "validation", "test"], [len(tr), len(va), len(te)], HERE / "charts" / "phase05_split.svg",
                "Rows per split (70 / 15 / 15)", horizontal=False)
    rep.image("charts/phase05_split.svg", "split sizes")
    store.save(HERE, "split", {"Xtr": X[tr], "Xva": X[va], "Xte": X[te], "ytr": y[tr], "yva": y[va], "yte": y[te],
                               "idx": (tr, va, te), "feature_order": f["params"]["feature_order"], "labels": LABELS})
    rep.save("phase05_split.md")


if __name__ == "__main__":
    main()
