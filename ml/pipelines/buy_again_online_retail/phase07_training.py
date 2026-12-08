"""Online Retail II · Phase 7: Model Training (steps 31 to 36).

 31  Model Training         fit all eight algorithms (class-weighted)
 32  Prediction Generation  P(came back) for training and validation customers
 33  Loss Calculation       binary cross-entropy, training vs validation
 34  Optimization           gradient descent and SGD loss curves
 35  Parameter Tuning       decision threshold tuned on validation
 36  Cross-Validation       5-fold CV of every algorithm

Output: reports/phase07_training.md, charts/phase07_*.svg, work/trained.pkl
Run: backend/.venv/Scripts/python.exe -I ml/pipelines/buy_again_online_retail/phase07_training.py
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

import retail_lib as L  # noqa: E402
from pipelines.common import algorithms as alg  # noqa: E402
from pipelines.common import charts  # noqa: E402
from pipelines.common.report import PhaseReport  # noqa: E402

CH = HERE / "charts"


def main() -> None:
    F = store.load(HERE, "features")
    S = store.load(HERE, "split")
    hp0 = store.load(HERE, "selection")["hp0"]
    rows = F["rows"]
    Xtr, Xva, ytr, yva, sw, va = S["Xtr"], S["Xva"], S["ytr"], S["yva"], S["sw"], S["va"]
    rep = PhaseReport(HERE, 7, L.TITLE, "phase07_training.py")

    rep.step(31)
    T = {}
    for n in alg.NAMES:
        t0 = time.time()
        T[n] = {"model": alg.build(n, 2, **hp0[n]).fit(Xtr, ytr, sw), "hp": hp0[n], "secs": time.time() - t0}
        print(f"  trained {n} in {T[n]['secs']:.1f}s", flush=True)
    rep.table(["Algorithm", "Training time"], [(n, f"{t['secs']:.2f} s") for n, t in T.items()])

    rep.step(32)
    for t in T.values():
        t["p_tr"] = t["model"].predict_proba(Xtr)[:, 1]
        t["p_va"] = t["model"].predict_proba(Xva)[:, 1]
    rep.table(["Customer", "P(came back), Logistic", "P(came back), Boosting", "Actual"],
              [(rows[va[j]]["customer_id"], round(T["Logistic Regression"]["p_va"][j], 3),
                round(T["Gradient Boosting"]["p_va"][j], 3), L.LABELS[yva[j]]) for j in range(6)])

    rep.step(33)
    for t in T.values():
        t["loss_tr"], t["loss_va"] = L.log_loss(ytr, t["p_tr"]), L.log_loss(yva, t["p_va"])
    rep.text(f"Binary cross-entropy (log loss); guessing the training share scores "
             f"{L.log_loss(yva, np.full(len(yva), ytr.mean())):.4f}.")
    rep.table(["Algorithm", "Training loss", "Validation loss", "Gap"],
              sorted([(n, round(t["loss_tr"], 4), round(t["loss_va"], 4), round(t["loss_va"] - t["loss_tr"], 4))
                      for n, t in T.items()], key=lambda r: r[2]))

    rep.step(34)
    gd = T["Gradient Descent"]["model"].loss_history
    sgd = T["Logistic Regression"]["model"].loss_history
    charts.lines({"full-batch gradient descent": gd}, CH / "phase07_gd_loss.svg",
                 "Gradient descent: training loss per iteration", xlabel="iteration", ylabel="weighted log loss")
    charts.lines({"mini-batch SGD (Logistic Regression)": sgd}, CH / "phase07_sgd_loss.svg",
                 "Mini-batch SGD: loss per epoch", xlabel="epoch", ylabel="log loss")
    rep.image("charts/phase07_gd_loss.svg", "gradient descent loss")
    rep.image("charts/phase07_sgd_loss.svg", "SGD loss")
    rep.text(f"Gradient descent repeats **w ← w − η ∂L/∂w**: loss {gd[0]:.4f} → {gd[-1]:.4f} over {len(gd)} "
             f"iterations. Mini-batch SGD gets there in {len(sgd)} passes over the data by taking a step per batch. "
             "Trees are grown greedily (best Gini split per node); boosting fits each new tree to the loss gradient.")

    rep.step(35)
    for t in T.values():
        t["thr"] = alg.tune_threshold(yva, t["p_va"])
        t["f1_plain"], t["f1_tuned"] = L.score(yva, t["p_va"], 0.5)["f1"], L.score(yva, t["p_va"], t["thr"])["f1"]
    rep.text("The cut-off on P(came back) is tuned on validation (0.05 to 0.95) to maximise F1 instead of using 0.5:")
    rep.table(["Algorithm", "Threshold", "Validation F1 at 0.5", "At tuned threshold"],
              [(n, t["thr"], round(t["f1_plain"], 4), round(t["f1_tuned"], 4)) for n, t in T.items()])

    rep.step(36)
    for n, t in T.items():
        t["cv"] = L.cv_f1(n, t["hp"], t["thr"], Xtr, ytr, sw)
    rep.text("5-fold cross-validation on the training customers (train on four folds, score the fifth):")
    rep.table(["Algorithm", "Mean F1", "Std", "Per fold"],
              sorted([(n, round(float(np.mean(t["cv"])), 4), round(float(np.std(t["cv"])), 4),
                       " ".join(f"{x:.3f}" for x in t["cv"])) for n, t in T.items()], key=lambda r: -r[1]))
    store.save(HERE, "trained", T)
    rep.save("phase07_training.md")


if __name__ == "__main__":
    main()
