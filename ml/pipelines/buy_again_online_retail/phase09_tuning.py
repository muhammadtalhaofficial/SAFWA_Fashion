"""Online Retail II · Phase 9: Hyperparameter Tuning (steps 41 to 44).

 41  Hyperparameter Selection     the search space of each candidate
 42  Grid Search / Random Search  grid for small spaces, random search for large ones
 43  Best Model Selection         by 5-fold cross-validation (validation alone is too small here)
 44  Validation                   overfitting check

Output: reports/phase09_tuning.md, work/tuning.pkl
Run: backend/.venv/Scripts/python.exe -I ml/pipelines/buy_again_online_retail/phase09_tuning.py
"""

from __future__ import annotations

import itertools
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

RANDOM_SAMPLES = 10
SPACE = {
    "Gradient Boosting": ({"n_estimators": [60, 120, 200], "learning_rate": [0.05, 0.1, 0.2], "max_depth": [2, 3, 4],
                           "min_leaf": [10, 30]}, "random"),
    "Random Forest": ({"n_estimators": [60, 120], "max_depth": [6, 8, 12], "min_leaf": [5, 10, 20], "max_features": [3, 5]},
                      "random"),
    "Decision Tree": ({"max_depth": [3, 4, 5, 6, 8], "min_leaf": [10, 20, 40]}, "grid"),
    "Logistic Regression": ({"lr": [0.1, 0.3], "l2": [1e-4, 1e-3, 1e-2]}, "grid"),
    "Gradient Descent": ({"lr": [0.2, 0.5, 1.0], "iterations": [300, 800]}, "grid"),
    "SVM": ({"lr": [0.05, 0.1, 0.2], "l2": [1e-4, 1e-3, 1e-2]}, "grid"),
    "KNN": ({"k": [5, 15, 25, 45, 75]}, "grid"),
    "Linear Regression": ({"l2": [0.1, 1, 10, 100]}, "grid"),
}


def main() -> None:
    S = store.load(HERE, "split")
    T = store.load(HERE, "trained")
    E = store.load(HERE, "evaluation")
    hp0 = store.load(HERE, "selection")["hp0"]
    Xtr, Xva, ytr, yva, sw = S["Xtr"], S["Xva"], S["ytr"], S["yva"], S["sw"]
    cands = E["candidates"]
    rep = PhaseReport(HERE, 9, L.TITLE, "phase09_tuning.py")

    rep.step(41)
    rep.table(["Algorithm", "Search", "Space"],
              [(n, SPACE[n][1], "; ".join(f"{k} ∈ {v}" for k, v in SPACE[n][0].items())) for n in cands])

    rep.step(42)
    rng = np.random.default_rng(42)
    results = []
    for n in cands:
        space, method = SPACE[n]
        allc = [dict(zip(space, v)) for v in itertools.product(*space.values())]
        cfgs = allc if method == "grid" or len(allc) <= RANDOM_SAMPLES else \
            [allc[i] for i in sorted(rng.choice(len(allc), RANDOM_SAMPLES, replace=False))]
        for hp in cfgs:
            hp = {**hp0[n], **hp}
            m = alg.build(n, 2, **hp).fit(Xtr, ytr, sw)
            p = m.predict_proba(Xva)[:, 1]
            t = alg.tune_threshold(yva, p)
            results.append({"algorithm": n, "hp": hp, "thr": t, "f1": L.score(yva, p, t)["f1"], "model": m})
        rs = sorted((r for r in results if r["algorithm"] == n), key=lambda r: -r["f1"])
        rep.text(f"**{n}** ({method} search, {len(rs)} configurations; start {T[n]['f1_tuned']:.4f}):")
        rep.table(["Configuration", "Threshold", "Validation F1"], [(L.fmt_hp(r["hp"]), r["thr"], round(r["f1"], 4)) for r in rs[:8]])

    rep.step(43)
    finalists = []
    for n in cands:
        top = max((r for r in results if r["algorithm"] == n), key=lambda r: r["f1"])
        start = {"algorithm": n, "hp": T[n]["hp"], "thr": T[n]["thr"], "f1": T[n]["f1_tuned"], "model": T[n]["model"]}
        for r in ([top, start] if top["hp"] != start["hp"] else [top]):
            r["cv"] = L.cv_f1(n, r["hp"], r["thr"], Xtr, ytr, sw)
            finalists.append(r)
    best = max(finalists, key=lambda r: np.mean(r["cv"]))
    rep.table(["Algorithm", "Configuration", "Validation F1", "5-fold CV F1 (mean ± std)"],
              [(r["algorithm"], L.fmt_hp(r["hp"]), round(r["f1"], 4), f"{np.mean(r['cv']):.4f} ± {np.std(r['cv']):.4f}")
               for r in sorted(finalists, key=lambda r: -np.mean(r["cv"]))])
    rep.text(f"With {len(yva):,} validation customers, one customer more or less moves F1 by about 0.001, so the gaps "
             "between configurations on validation alone are mostly noise. The final choice therefore uses **5-fold "
             f"cross-validation** over the {len(ytr):,} training customers (every customer is scored once), for each "
             "candidate's best tuned configuration and its starting configuration.")
    rep.text(f"**Selected: {best['algorithm']}** ({L.fmt_hp(best['hp'])}), threshold {best['thr']}: CV F1 "
             f"**{np.mean(best['cv']):.4f}**, validation F1 {best['f1']:.4f}.")

    rep.step(44)
    f1_tr = L.score(ytr, best["model"].predict_proba(Xtr)[:, 1], best["thr"])["f1"]
    name = best["algorithm"]
    rep.table(["Check", "Value"], [("Training F1", round(f1_tr, 4)), ("Validation F1", round(best["f1"], 4)),
                                   ("Gap", round(f1_tr - best["f1"], 4)),
                                   ("5-fold CV F1 (tuned)", f"{np.mean(best['cv']):.4f} ± {np.std(best['cv']):.4f}"),
                                   ("5-fold CV F1 (start)", f"{np.mean(T[name]['cv']):.4f} ± {np.std(T[name]['cv']):.4f}")])
    rep.text("Small train–validation gap: no serious overfitting." if f1_tr - best["f1"] < 0.05 else
             "Training F1 is clearly above validation: the model fits the training customers more closely than "
             "new ones; the test set in Phase 10 gives the honest number.")
    store.save(HERE, "tuning", {"best": best, "train_f1": f1_tr})
    rep.save("phase09_tuning.md")


if __name__ == "__main__":
    main()
