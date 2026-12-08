"""RentTheRunway · Phase 7: Model Training (steps 31 to 36).

 31  Model Training         fit all eight algorithms on the training set
 32  Prediction Generation  class probabilities for training and validation rows
 33  Loss Calculation       cross-entropy (log loss) on training and validation
 34  Optimization           how gradient-based models drive the loss down
 35  Parameter Tuning       per-class decision thresholds, tuned on validation
 36  Cross-Validation       5-fold stability check

Output: reports/phase07_training.md, charts/phase07_*.svg, work/trained.pkl
Run: backend/.venv/Scripts/python.exe -I ml/pipelines/size_fit_renttherunway/phase07_training.py   (about 15 minutes)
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

import models  # noqa: E402
from common.np_ml import LABELS, stratified_split, tune_decision_weights  # noqa: E402
from pipelines.common import charts, metrics  # noqa: E402
from pipelines.common.report import PhaseReport  # noqa: E402

CH = HERE / "charts"
CV_FOLDS = 5
CV_ROWS = 30_000


def log_loss(y, P) -> float:
    return float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1)).mean())


def macro_f1(y, P, w=None) -> float:
    pred = (P * (w if w is not None else 1)).argmax(axis=1)
    return metrics.classification(y, pred, labels=LABELS)["f1_macro"]


def main() -> None:
    d = store.load(HERE, "split")
    f = store.load(HERE, "features")
    sel = store.load(HERE, "selection")
    rep = PhaseReport(HERE, 7, "RentTheRunway clothing fit", "phase07_training.py")
    Xtr, ytr, Xva, yva = d["Xtr"], d["ytr"], d["Xva"], d["yva"]
    cw = np.array(f["class_weights"])
    sw = cw[ytr]

    rep.step(31)
    trained, rows = {}, []
    for name, hp in sel["init"].items():
        t0 = time.time()
        m = models.build(name, **hp).fit(Xtr, ytr, sw)
        secs = time.time() - t0
        trained[name] = {"model": m, "hp": hp, "train_seconds": secs}
        rows.append((name, f"{secs:.1f} s", ", ".join(f"{k}={v}" for k, v in hp.items())))
        print(f"  trained {name} in {secs:.1f}s")
    rep.text(f"Each algorithm learned from the {len(ytr):,} training rows, with the class weights from step 24 "
             f"(small {cw[0]:.2f}, fit {cw[1]:.2f}, large {cw[2]:.2f}).")
    rep.table(["Algorithm", "Training time", "Hyperparameters"], rows)

    rep.step(32)
    for name, t in trained.items():
        t["proba_tr"] = t["model"].predict_proba(Xtr)
        t["proba_va"] = t["model"].predict_proba(Xva)
    ex = trained["Gradient Boosting"]["proba_va"][:5]
    rep.text("Every model outputs a probability for each class; the predicted class is the largest one. "
             "First five validation rows, Gradient Boosting:")
    rep.table(["Row", "P(small)", "P(fit)", "P(large)", "Predicted", "Actual"],
              [(i + 1, round(p[0], 3), round(p[1], 3), round(p[2], 3), LABELS[int(p.argmax())], LABELS[int(yva[i])])
               for i, p in enumerate(ex)])

    rep.step(33)
    rows = []
    for name, t in trained.items():
        t["loss_tr"], t["loss_va"] = log_loss(ytr, t["proba_tr"]), log_loss(yva, t["proba_va"])
        rows.append((name, round(t["loss_tr"], 4), round(t["loss_va"], 4), round(t["loss_va"] - t["loss_tr"], 4)))
    rep.text("Loss = cross-entropy (log loss), −mean log P(actual class). Lower is better; a large gap between "
             "validation and training loss is a sign of overfitting. (Guessing the class shares gives "
             f"{log_loss(yva, np.tile(np.bincount(ytr) / len(ytr), (len(yva), 1))):.4f}.)")
    rep.table(["Algorithm", "Training loss", "Validation loss", "Gap"], sorted(rows, key=lambda r: r[2]))

    rep.step(34)
    curves = {n: trained[n]["model"].loss_history for n in ("Logistic Regression", "Gradient Descent", "SVM")}
    gd = curves["Gradient Descent"]
    charts.lines({"Gradient Descent (full batch)": gd}, CH / "phase07_gd_loss.svg",
                 "Full-batch gradient descent: training loss per iteration", xlabel="iteration", ylabel="weighted log loss")
    charts.lines({"Logistic Regression (mini-batch SGD)": curves["Logistic Regression"]}, CH / "phase07_sgd_loss.svg",
                 "Mini-batch gradient descent: training loss per epoch", xlabel="epoch", ylabel="weighted log loss")
    charts.lines({"SVM hinge loss": curves["SVM"]}, CH / "phase07_svm_loss.svg", "SVM: hinge loss per epoch",
                 xlabel="epoch", ylabel="weighted hinge loss")
    rep.text("Logistic Regression, Gradient Descent and SVM have no closed-form solution; they start from zero "
             "weights and repeatedly step against the gradient of the loss: **w ← w − learning rate × ∂loss/∂w** "
             "(plus a small L2 penalty that keeps weights from growing without limit).")
    rep.table(["Model", "Optimiser", "Steps", "Loss at start", "Loss at end"], [
        ("Gradient Descent", "full-batch gradient descent", f"{len(gd)} iterations", round(gd[0], 4), round(gd[-1], 4)),
        ("Logistic Regression", "mini-batch SGD (2,048 rows per step)", f"{len(curves['Logistic Regression'])} epochs",
         round(curves["Logistic Regression"][0], 4), round(curves["Logistic Regression"][-1], 4)),
        ("SVM", "mini-batch sub-gradient descent on hinge loss", f"{len(curves['SVM'])} epochs",
         round(curves["SVM"][0], 4), round(curves["SVM"][-1], 4))])
    for p, alt in [("phase07_gd_loss.svg", "gradient descent loss"), ("phase07_sgd_loss.svg", "SGD loss"),
                   ("phase07_svm_loss.svg", "SVM loss")]:
        rep.image(f"charts/{p}", alt)
    rep.text("Linear Regression is solved exactly (normal equations); the tree models are optimised greedily, "
             "choosing at each node the split that most reduces impurity, and Gradient Boosting fits each new tree "
             "to the gradient of the log loss.")

    rep.step(35)
    rows = []
    for name, t in trained.items():
        t["decision_weights"] = tune_decision_weights(yva, t["proba_va"])
        before, after = macro_f1(yva, t["proba_va"]), macro_f1(yva, t["proba_va"], t["decision_weights"])
        t["f1_va_plain"], t["f1_va_tuned"] = before, after
        rows.append((name, ", ".join(f"{w:.1f}" for w in t["decision_weights"]), round(before, 4), round(after, 4)))
    rep.text("Each model's probabilities are multiplied by a per-class weight before taking the largest. The weights "
             "for 'small' and 'large' are searched from 0.4 to 3.0 on the **validation** set to maximise macro F1 "
             "('fit' stays 1). This moves the decision boundary without retraining. (Hyperparameters of the "
             "algorithms themselves are tuned in Phase 9.)")
    rep.table(["Algorithm", "Weights (small, fit, large)", "Validation macro F1 before", "After"], rows)

    rep.step(36)
    sub, _, _ = stratified_split(ytr, (CV_ROWS / len(ytr), 0, 1 - CV_ROWS / len(ytr)), seed=7)
    Xs, ys = Xtr[sub], ytr[sub]
    folds = [np.array(f_) for f_ in np.array_split(np.random.default_rng(0).permutation(len(ys)), CV_FOLDS)]
    rows, cv = [], {}
    for name, t in trained.items():
        scores = []
        for k in range(CV_FOLDS):
            te_ = folds[k]
            tr_ = np.concatenate([folds[j] for j in range(CV_FOLDS) if j != k])
            m = models.build(name, **t["hp"]).fit(Xs[tr_], ys[tr_], cw[ys[tr_]])
            scores.append(macro_f1(ys[te_], m.predict_proba(Xs[te_]), t["decision_weights"]))
        cv[name] = scores
        t["cv_scores"] = scores
        rows.append((name, round(float(np.mean(scores)), 4), round(float(np.std(scores)), 4),
                     " ".join(f"{s:.3f}" for s in scores)))
        print(f"  CV {name}: {np.mean(scores):.4f} ± {np.std(scores):.4f}")
    rep.text(f"{CV_FOLDS}-fold cross-validation on a stratified sample of {len(ys):,} training rows (the full set "
             "would take hours for the slower models): train on 4 folds, score macro F1 on the fifth, repeat. A "
             "small standard deviation means the result does not depend on which rows happen to be in the split.")
    rep.table(["Algorithm", "Mean macro F1", "Std", "Per fold"], sorted(rows, key=lambda r: -r[1]))

    for t in trained.values():
        t.pop("proba_tr", None)
    store.save(HERE, "trained", trained)
    rep.save("phase07_training.md")


if __name__ == "__main__":
    main()
