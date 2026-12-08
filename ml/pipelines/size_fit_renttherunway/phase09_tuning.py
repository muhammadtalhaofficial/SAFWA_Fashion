"""RentTheRunway · Phase 9: Hyperparameter Tuning (steps 41 to 44).

 41  Hyperparameter Selection     which settings of each candidate to search, and why
 42  Grid Search / Random Search  grid where the space is small, random sample where it is large
 43  Best Model Selection         best configuration on validation macro F1
 44  Validation                   confirm the gain is real and not overfitting

Only the top candidates from Phase 8 are tuned. Every configuration is trained on the
training set and scored on the validation set; the test set is still untouched.

Output: reports/phase09_tuning.md, charts/phase09_*.svg, work/tuned.pkl
Run: backend/.venv/Scripts/python.exe -I ml/pipelines/size_fit_renttherunway/phase09_tuning.py   (about 20 minutes)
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

import models  # noqa: E402
from common.np_ml import LABELS, stratified_split, tune_decision_weights  # noqa: E402
from pipelines.common import charts, metrics  # noqa: E402
from pipelines.common.report import PhaseReport  # noqa: E402

CH = HERE / "charts"
RANDOM_SAMPLES = 8
# algorithm -> (search space, method, why these hyperparameters)
SPACE = {
    "Gradient Boosting": ({"n_estimators": [60, 100, 140], "learning_rate": [0.1, 0.2, 0.3], "max_depth": [3, 4],
                           "min_leaf": [150, 300]}, "random",
                          "number of trees and learning rate trade speed of learning against overfitting; depth "
                          "sets how many features one tree can combine; min_leaf stops tiny, noisy leaves"),
    "Random Forest": ({"n_estimators": [25, 40], "max_depth": [12, 16], "min_leaf": [60, 120], "max_features": [8, 14]},
                      "random", "more trees lower variance; depth and leaf size control how detailed each tree is; "
                                "max_features controls how different the trees are"),
    "Decision Tree": ({"max_depth": [8, 10, 12, 14], "min_leaf": [100, 250, 500]}, "grid",
                      "depth and minimum leaf size are the two levers between underfitting and overfitting"),
    "Logistic Regression": ({"lr": [0.1, 0.3], "l2": [1e-5, 1e-4, 1e-3]}, "grid",
                            "learning rate sets step size; L2 strength sets how much weights are shrunk"),
    "Gradient Descent": ({"lr": [0.2, 0.5, 1.0], "iterations": [300, 600]}, "grid",
                         "step size and number of steps decide whether the optimiser converges"),
    "SVM": ({"lr": [0.05, 0.1, 0.2], "l2": [1e-5, 1e-4, 1e-3]}, "grid", "step size and margin regularisation"),
    "KNN": ({"k": [15, 25, 45, 75]}, "grid", "k balances noise (small k) against blurring classes together (large k)"),
    "Linear Regression": ({"l2": [0.1, 1, 10, 100]}, "grid", "ridge strength"),
}


def configs(space: dict, method: str, rng) -> list[dict]:
    allc = [dict(zip(space, v)) for v in itertools.product(*space.values())]
    if method == "grid" or len(allc) <= RANDOM_SAMPLES:
        return allc
    idx = rng.choice(len(allc), RANDOM_SAMPLES, replace=False)
    return [allc[i] for i in sorted(idx)]


def f1(y, P, w):
    return metrics.classification(y, (P * w).argmax(axis=1), labels=LABELS)["f1_macro"]


def main() -> None:
    d = store.load(HERE, "split")
    f = store.load(HERE, "features")
    trained = store.load(HERE, "trained")
    ev = store.load(HERE, "evaluation")
    rep = PhaseReport(HERE, 9, "RentTheRunway clothing fit", "phase09_tuning.py")
    Xtr, ytr, Xva, yva = d["Xtr"], d["ytr"], d["Xva"], d["yva"]
    cw = np.array(f["class_weights"])
    cands = ev["candidates"]
    rng = np.random.default_rng(42)

    rep.step(41)
    rep.text(f"Candidates from Phase 8: **{', '.join(cands)}**.")
    rep.table(["Algorithm", "Hyperparameters searched", "Values", "Why"],
              [(n, ", ".join(SPACE[n][0]), "; ".join(f"{k} ∈ {v}" for k, v in SPACE[n][0].items()), SPACE[n][2])
               for n in cands])

    rep.step(42)
    results = []
    for name in cands:
        space, method, _ = SPACE[name]
        cfgs = configs(space, method, rng)
        print(f"  {name}: {method} search, {len(cfgs)} configurations")
        for hp in cfgs:
            t0 = time.time()
            m = models.build(name, **hp).fit(Xtr, ytr, cw[ytr])
            P = m.predict_proba(Xva)
            w = tune_decision_weights(yva, P)
            score = f1(yva, P, w)
            results.append({"algorithm": name, "hp": hp, "f1": score, "weights": w, "model": m,
                            "seconds": time.time() - t0, "method": method})
            print(f"    {hp} -> {score:.4f} ({time.time() - t0:.0f}s)")
    rep.text("Each configuration: train on the training set → probabilities on validation → tune decision "
             "thresholds on validation → validation macro F1. **Grid search** tries every combination (small "
             f"spaces); **random search** tries {RANDOM_SAMPLES} random combinations from a large space, which "
             "usually finds a near-best setting for a fraction of the cost.")
    for name in cands:
        rs = sorted((r for r in results if r["algorithm"] == name), key=lambda r: -r["f1"])
        default_f1 = trained[name]["f1_va_tuned"]
        rep.text(f"**{name}** ({rs[0]['method']} search, {len(rs)} configurations; starting configuration scored "
                 f"{default_f1:.4f}):")
        rep.table(["Configuration", "Validation macro F1", "Time"],
                  [(", ".join(f"{k}={v}" for k, v in r["hp"].items()), round(r["f1"], 4), f"{r['seconds']:.0f} s") for r in rs])

    rep.step(43)
    best = max(results, key=lambda r: r["f1"])
    per_alg = {n: max((r for r in results if r["algorithm"] == n), key=lambda r: r["f1"]) for n in cands}
    charts.bars([f"{n} (start)" for n in cands] + [f"{n} (tuned)" for n in cands],
                [trained[n]["f1_va_tuned"] for n in cands] + [per_alg[n]["f1"] for n in cands],
                CH / "phase09_tuning.svg", "Validation macro F1 before and after tuning", value_fmt=lambda v: f"{v:.3f}",
                highlight={f"{best['algorithm']} (tuned)"})
    rep.image("charts/phase09_tuning.svg", "tuning gains")
    rep.table(["Algorithm", "Start", "Best tuned", "Gain", "Best configuration"],
              [(n, round(trained[n]["f1_va_tuned"], 4), round(per_alg[n]["f1"], 4),
                round(per_alg[n]["f1"] - trained[n]["f1_va_tuned"], 4), ", ".join(f"{k}={v}" for k, v in per_alg[n]["hp"].items()))
               for n in cands])
    rep.text(f"**Selected model: {best['algorithm']}** with {', '.join(f'{k}={v}' for k, v in best['hp'].items())}, "
             f"validation macro F1 **{best['f1']:.4f}**, decision weights "
             f"({', '.join(f'{w:.1f}' for w in best['weights'])}).")

    rep.step(44)
    m = best["model"]
    Ptr = m.predict_proba(Xtr)
    f1_tr, f1_va = f1(ytr, Ptr, best["weights"]), best["f1"]
    sub, _, _ = stratified_split(ytr, (30000 / len(ytr), 0, 1 - 30000 / len(ytr)), seed=7)
    Xs, ys = Xtr[sub], ytr[sub]
    folds = np.array_split(np.random.default_rng(0).permutation(len(ys)), 5)
    cv_best = []
    for k in range(5):
        tr_ = np.concatenate([folds[j] for j in range(5) if j != k])
        mm = models.build(best["algorithm"], **best["hp"]).fit(Xs[tr_], ys[tr_], cw[ys[tr_]])
        cv_best.append(f1(ys[folds[k]], mm.predict_proba(Xs[folds[k]]), best["weights"]))
    start_cv = trained[best["algorithm"]]["cv_scores"]
    rep.table(["Check", "Value"], [
        ("Training macro F1", round(f1_tr, 4)), ("Validation macro F1", round(f1_va, 4)),
        ("Gap (train − validation)", round(f1_tr - f1_va, 4)),
        ("5-fold CV, tuned configuration", f"{np.mean(cv_best):.4f} ± {np.std(cv_best):.4f}"),
        ("5-fold CV, starting configuration", f"{np.mean(start_cv):.4f} ± {np.std(start_cv):.4f}"),
    ])
    gap_ok = f1_tr - f1_va < 0.05
    rep.text(("The gap between training and validation is small, so the tuned model is not memorising the "
              "training rows. " if gap_ok else "The training score is clearly higher than validation: some "
              "overfitting, kept in mind for Phase 10. ")
             + ("Cross-validation on different rows confirms the tuned setting is at least as good as the start, "
                "so the gain is not an accident of the validation split."
                if np.mean(cv_best) >= np.mean(start_cv) - np.std(start_cv) else
                "Cross-validation does not confirm the gain, so it may partly be noise in the validation split."))

    for r in results:
        if r is not best:
            r["model"] = None  # keep the pickle small
    store.save(HERE, "tuned", {"best": best, "per_algorithm": {n: {k: v for k, v in r.items() if k != "model"}
                                                               for n, r in per_alg.items()},
                               "search": [{k: v for k, v in r.items() if k != "model"} for r in results],
                               "f1_train": f1_tr, "cv_best": cv_best})
    rep.save("phase09_tuning.md")


if __name__ == "__main__":
    main()
