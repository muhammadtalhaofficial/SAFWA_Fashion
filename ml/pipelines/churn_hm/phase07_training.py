"""H&M · Phase 7: Model Training (steps 31 to 36).

 31  Model Training         fit all eight algorithms on the training customers (class-weighted)
 32  Prediction Generation  P(bought again) for training and validation customers
 33  Loss Calculation       binary cross-entropy (log loss), training vs validation
 34  Optimization           gradient descent / SGD loss curves; how trees are grown
 35  Parameter Tuning       decision threshold tuned on validation
 36  Cross-Validation       5-fold CV of every algorithm

Output: reports/phase07_training.md, charts/phase07_*.svg, work/trained.pkl
Run: backend/.venv/Scripts/python.exe -I ml/pipelines/churn_hm/phase07_training.py   (about 10 minutes)
"""

from __future__ import annotations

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
CV_ROWS = 20_000  # 5-fold CV of all eight models on a 20k-customer subset of the training set


def main() -> None:
    S = store.load(HERE, "split")
    hp0 = store.load(HERE, "selection")["hp0"]
    F = store.load(HERE, "features")
    rep = PhaseReport(HERE, 7, "H&M customer churn", "phase07_training.py")
    Xtr, Xva, ytr, yva = S["Xtr"], S["Xva"], S["ytr"], S["yva"]
    cw = np.array(S["class_weights"])
    sw = cw[ytr]

    rep.step(31)
    T = {}
    for n in alg.NAMES:
        t0 = time.time()
        m = alg.build(n, 2, **hp0[n]).fit(Xtr, ytr, sw)
        T[n] = {"model": m, "hp": hp0[n], "secs": time.time() - t0}
        print(f"  trained {n} in {T[n]['secs']:.1f}s", flush=True)
    rep.table(["Algorithm", "Training time", "Hyperparameters"], [(n, f"{t['secs']:.1f} s", H.fmt_hp(t["hp"])) for n, t in T.items()])
    rep.text(f"Every model learns from the same {len(ytr):,} training customers, each weighted by its class weight "
             "(Phase 4) so that the 17% who buy again count as much as the 83% who do not.")

    rep.step(32)
    for t in T.values():
        t0 = time.time()
        t["p_tr"] = t["model"].predict_proba(Xtr)[:, 1]
        t["p_va"] = t["model"].predict_proba(Xva)[:, 1]
        t["pred_secs"] = time.time() - t0
    rows, va = F["rows"], S["va"]
    rep.table(["Customer", "Days since last", "Visits last 8w", "P, Logistic", "P, Boosting", "P, Forest", "Actual"],
              [(f"#{rows[va[j]]['customer_idx']}", int(rows[va[j]]["recency_days"]), round(float(np.expm1(rows[va[j]]["visits_last_8w"]))),
                round(T["Logistic Regression"]["p_va"][j], 3), round(T["Gradient Boosting"]["p_va"][j], 3),
                round(T["Random Forest"]["p_va"][j], 3), H.LABELS[yva[j]]) for j in range(8)])
    rep.text("Each model outputs P(bought again) per customer; churn risk = 1 − P. Class weighting shifts the "
             "probabilities up (the model sees a balanced world), so the threshold is tuned in step 35 rather than "
             "fixed at 0.5.")

    rep.step(33)
    for t in T.values():
        t["loss_tr"], t["loss_va"] = H.log_loss(ytr, t["p_tr"]), H.log_loss(yva, t["p_va"])
    rep.text("Binary cross-entropy L = −mean(y·log p + (1 − y)·log(1 − p)). Guessing the training share for everyone "
             f"scores {H.log_loss(yva, np.full(len(yva), ytr.mean())):.4f} on validation. (The class-weighted models "
             "are optimised for a balanced world, so their unweighted log loss is higher than their ranking quality "
             "suggests; ROC-AUC in Phase 8 is unaffected.)")
    rep.table(["Algorithm", "Training loss", "Validation loss", "Gap (overfitting)"],
              sorted([(n, round(t["loss_tr"], 4), round(t["loss_va"], 4), round(t["loss_va"] - t["loss_tr"], 4))
                      for n, t in T.items()], key=lambda r: r[2]))

    rep.step(34)
    gd = T["Gradient Descent"]["model"].loss_history
    sgd = T["Logistic Regression"]["model"].loss_history
    charts.lines({"full-batch gradient descent": gd}, CH / "phase07_gd_loss.svg",
                 "Gradient descent: weighted training loss per iteration", xlabel="iteration", ylabel="log loss")
    charts.lines({"mini-batch SGD (Logistic Regression)": sgd}, CH / "phase07_sgd_loss.svg",
                 "Mini-batch SGD: training loss per epoch", xlabel="epoch", ylabel="log loss")
    rep.image("charts/phase07_gd_loss.svg", "gradient descent loss")
    rep.image("charts/phase07_sgd_loss.svg", "SGD loss")
    rep.text(f"Gradient descent repeats **w ← w − η·∂L/∂w** over all training customers: loss {gd[0]:.4f} → "
             f"{gd[-1]:.4f} in {len(gd)} iterations. Mini-batch SGD takes a step after every batch of "
             f"{hp0['Logistic Regression']['batch_size']} customers and reaches a similar loss in {len(sgd)} passes. "
             "The SVM minimises hinge loss the same way. Trees are not fitted by gradients: each node takes the split "
             "with the largest drop in Gini impurity (histogram of 32 bins per feature); the forest averages trees "
             "grown on bootstrap samples; boosting fits each new tree to the gradient of the log loss of the trees "
             "before it.")

    rep.step(35)
    for t in T.values():
        t["thr"] = alg.tune_threshold(yva, t["p_va"])
        t["f1_05"], t["f1_thr"] = H.score(yva, t["p_va"], 0.5)["f1"], H.score(yva, t["p_va"], t["thr"])["f1"]
    rep.text("The decision threshold on P(bought again) is a parameter of the decision, not of the model. It is "
             "searched from 0.05 to 0.95 on validation to maximise F1:")
    rep.table(["Algorithm", "Tuned threshold", "Validation F1 at 0.5", "At tuned threshold"],
              [(n, t["thr"], round(t["f1_05"], 4), round(t["f1_thr"], 4)) for n, t in T.items()])

    rep.step(36)
    rng = np.random.default_rng(0)
    sub = rng.choice(len(ytr), min(CV_ROWS, len(ytr)), replace=False)
    folds = np.array_split(rng.permutation(sub), 5)
    for n, t in T.items():
        s, a = [], []
        for k in range(5):
            fit_i = np.concatenate([folds[j] for j in range(5) if j != k])
            mm = alg.build(n, 2, **t["hp"]).fit(Xtr[fit_i], ytr[fit_i], sw[fit_i])
            p = mm.predict_proba(Xtr[folds[k]])[:, 1]
            m = H.score(ytr[folds[k]], p, t["thr"])
            s.append(m["f1"])
            a.append(m["roc_auc"])
        t["cv_f1"], t["cv_auc"] = s, a
        print(f"  CV {n}: F1 {np.mean(s):.4f}", flush=True)
    rep.text(f"5-fold cross-validation: {len(sub):,} training customers are cut into five folds; each model is trained "
             "on four and scored on the fifth, five times. (All eight models on all 70,000 customers five times would "
             "take hours with the from-scratch implementations; 20,000 customers keep about 3,400 positives per run, "
             "enough for a stable estimate.) The spread shows how much a score depends on which customers are seen.")
    rep.table(["Algorithm", "CV F1 mean", "Std", "CV ROC-AUC mean", "Per-fold F1"],
              sorted([(n, round(float(np.mean(t["cv_f1"])), 4), round(float(np.std(t["cv_f1"])), 4),
                       round(float(np.mean(t["cv_auc"])), 4), " ".join(f"{x:.3f}" for x in t["cv_f1"]))
                      for n, t in T.items()], key=lambda r: -r[1]))
    store.save(HERE, "trained", T)
    rep.save("phase07_training.md")


if __name__ == "__main__":
    main()
