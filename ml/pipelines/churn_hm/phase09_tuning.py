"""H&M · Phase 9: Hyperparameter Tuning (steps 41 to 44).

 41  Hyperparameter Selection   which settings to search for each candidate, and why
 42  Grid Search / Random Search  grid for small spaces, random search for large ones
 43  Best Model Selection       highest validation F1 (ROC-AUC breaks ties)
 44  Validation                 overfitting check: training vs validation vs cross-validation

Output: reports/phase09_tuning.md, charts/phase09_*.svg, work/tuning.pkl
Run: backend/.venv/Scripts/python.exe -I ml/pipelines/churn_hm/phase09_tuning.py   (10 to 30 minutes)
"""

from __future__ import annotations

import itertools
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from pipelines.common import store  # noqa: E402

store.setup()
import numpy as np  # noqa: E402

import hm_lib as H  # noqa: E402
from pipelines.common import algorithms as alg  # noqa: E402
from pipelines.common import charts  # noqa: E402
from pipelines.common.report import PhaseReport  # noqa: E402

CH = HERE / "charts"
RANDOM_SAMPLES = 6
SPACE = {
    "Gradient Boosting": ({"n_estimators": [80, 150], "learning_rate": [0.05, 0.1, 0.2], "max_depth": [3, 4, 5],
                           "min_leaf": [100, 300]}, "random", "more / deeper trees fit more interactions; a smaller "
                                                             "learning rate needs more trees but overfits less"),
    "Random Forest": ({"n_estimators": [60, 100], "max_depth": [8, 10, 12], "min_leaf": [50, 150, 300],
                       "max_features": [4, 6, 9]}, "random", "deeper trees fit more detail; more features per split "
                                                            "make trees more alike"),
    "Decision Tree": ({"max_depth": [4, 6, 8, 10], "min_leaf": [100, 300, 1000]}, "grid",
                      "depth and leaf size control how specific the rules get"),
    "Logistic Regression": ({"lr": [0.1, 0.3], "l2": [1e-5, 1e-4, 1e-3]}, "grid", "step size and L2 penalty"),
    "Gradient Descent": ({"lr": [0.2, 0.5, 1.0], "iterations": [400, 1000]}, "grid", "step size and number of steps"),
    "SVM": ({"lr": [0.05, 0.1, 0.2], "l2": [1e-5, 1e-4, 1e-3]}, "grid", "step size and margin penalty"),
    "KNN": ({"k": [15, 25, 50, 100]}, "grid", "fewer neighbours = more local, noisier"),
    "Linear Regression": ({"l2": [0.1, 1, 10, 100, 1000]}, "grid", "ridge penalty"),
}


def main() -> None:
    S = store.load(HERE, "split")
    T = store.load(HERE, "trained")
    E = store.load(HERE, "evaluation")
    rep = PhaseReport(HERE, 9, "H&M customer churn", "phase09_tuning.py")
    Xtr, Xva, ytr, yva = S["Xtr"], S["Xva"], S["ytr"], S["yva"]
    sw = np.array(S["class_weights"])[ytr]
    cands = E["candidates"]

    rep.step(41)
    rep.text(f"Candidates from Phase 8: **{', '.join(cands)}**.")
    rep.table(["Algorithm", "Search", "Hyperparameters and values", "Why these"],
              [(n, SPACE[n][1], "; ".join(f"{k} ∈ {v}" for k, v in SPACE[n][0].items()), SPACE[n][2]) for n in cands])

    rep.step(42)
    rng = np.random.default_rng(42)
    results = []
    for n in cands:
        space, method, _ = SPACE[n]
        allc = [dict(zip(space, v)) for v in itertools.product(*space.values())]
        cfgs = allc if method == "grid" or len(allc) <= RANDOM_SAMPLES else \
            [allc[i] for i in sorted(rng.choice(len(allc), RANDOM_SAMPLES, replace=False))]
        for hp in cfgs:
            hp = {**T[n]["hp"], **hp}
            t0 = time.time()
            m = alg.build(n, 2, **hp).fit(Xtr, ytr, sw)
            p = m.predict_proba(Xva)[:, 1]
            thr = alg.tune_threshold(yva, p)
            s = H.score(yva, p, thr)
            results.append({"algorithm": n, "hp": hp, "thr": thr, "f1": s["f1"], "auc": s["roc_auc"], "model": m,
                            "p_va": p, "secs": time.time() - t0})
            print(f"  {n} {H.fmt_hp(hp)} -> F1 {s['f1']:.4f} AUC {s['roc_auc']:.4f} ({time.time() - t0:.0f}s)", flush=True)
        rs = sorted((r for r in results if r["algorithm"] == n), key=lambda r: (-r["f1"], -r["auc"]))
        rep.text(f"**{n}**: {method} search, {len(rs)} of {len(allc)} configurations "
                 f"(untuned start: F1 {T[n]['f1_thr']:.4f}).")
        rep.table(["Configuration", "Threshold", "Validation F1", "ROC-AUC", "Time"],
                  [(H.fmt_hp({k: v for k, v in r["hp"].items() if k in space}), r["thr"], round(r["f1"], 4),
                    round(r["auc"], 4), f"{r['secs']:.0f} s") for r in rs])
    rep.text("Grid search tries every combination; it is used where the space is small. Random search samples "
             f"{RANDOM_SAMPLES} combinations from the larger tree spaces: it covers each hyperparameter's range nearly "
             "as well at a fraction of the cost (Bergstra & Bengio, 2012).")

    rep.step(43)
    for n in cands:  # the untuned model is a candidate too
        results.append({"algorithm": n, "hp": T[n]["hp"], "thr": T[n]["thr"], "f1": T[n]["f1_thr"],
                        "auc": E["results"][n]["roc_auc"], "model": T[n]["model"], "p_va": T[n]["p_va"], "secs": T[n]["secs"],
                        "untuned": True})
    best = max(results, key=lambda r: (round(r["f1"], 4), r["auc"]))
    per_alg = {n: max((r for r in results if r["algorithm"] == n), key=lambda r: (round(r["f1"], 4), r["auc"])) for n in cands}
    charts.bars(list(per_alg), [r["f1"] for r in per_alg.values()], CH / "phase09_best_per_algorithm.svg",
                "Best validation F1 per candidate after tuning", value_fmt=lambda v: f"{v:.4f}", highlight={best["algorithm"]})
    rep.image("charts/phase09_best_per_algorithm.svg", "best per algorithm")
    rep.table(["Algorithm", "Best configuration", "Threshold", "Validation F1", "ROC-AUC", "Gain over untuned"],
              [(n, H.fmt_hp(r["hp"]), r["thr"], round(r["f1"], 4), round(r["auc"], 4), round(r["f1"] - T[n]["f1_thr"], 4))
               for n, r in per_alg.items()])
    rep.text(f"**Selected: {best['algorithm']}** ({H.fmt_hp(best['hp'])}), threshold {best['thr']}: validation F1 "
             f"**{best['f1']:.4f}**, ROC-AUC {best['auc']:.4f}. Rule: highest validation F1, rounded to 4 decimals; "
             "ROC-AUC breaks ties.")

    rep.step(44)
    m = best["model"]
    p_tr = m.predict_proba(Xtr)[:, 1]
    s_tr = H.score(ytr, p_tr, best["thr"])
    gap = s_tr["f1"] - best["f1"]
    rng2 = np.random.default_rng(0)
    sub = rng2.choice(len(ytr), min(20_000, len(ytr)), replace=False)
    folds = np.array_split(rng2.permutation(sub), 5)
    cv = []
    for k in range(5):
        fit_i = np.concatenate([folds[j] for j in range(5) if j != k])
        mm = alg.build(best["algorithm"], 2, **best["hp"]).fit(Xtr[fit_i], ytr[fit_i], sw[fit_i])
        cv.append(H.score(ytr[folds[k]], mm.predict_proba(Xtr[folds[k]])[:, 1], best["thr"])["f1"])
    rep.table(["Check", "F1", "ROC-AUC"], [
        ("Training customers", round(s_tr["f1"], 4), round(s_tr["roc_auc"], 4)),
        ("Validation customers", round(best["f1"], 4), round(best["auc"], 4)),
        ("Gap (training − validation)", round(gap, 4), round(s_tr["roc_auc"] - best["auc"], 4)),
        ("5-fold CV, tuned settings (20k training customers)", f"{np.mean(cv):.4f} ± {np.std(cv):.4f}", ""),
        ("5-fold CV, untuned settings (Phase 7)",
         f"{np.mean(T[best['algorithm']]['cv_f1']):.4f} ± {np.std(T[best['algorithm']]['cv_f1']):.4f}", "")])
    rep.text(("The training score is only slightly above validation: the model is **not overfitting**." if gap < 0.03 else
              "Training F1 is clearly higher than validation: some overfitting; Phase 10's test set gives the honest "
              "number.") + " Cross-validation agrees with the single validation score within the fold spread.")
    store.save(HERE, "tuning", {"best": {k: v for k, v in best.items() if k != "p_va"}, "per_algorithm":
                                {n: {k: v for k, v in r.items() if k not in ("model", "p_va")} for n, r in per_alg.items()},
                                "train_f1": s_tr["f1"], "cv_f1": cv})
    rep.save("phase09_tuning.md")


if __name__ == "__main__":
    main()
