"""RentTheRunway · Phase 8: Model Evaluation (steps 37 to 40).

 37  Performance Evaluation  every model on the validation set (test set still unused)
 38  Classification Metrics  accuracy, precision, recall, F1, confusion matrix, ROC-AUC
 39  Regression Metrics      MAE, MSE, RMSE, R² of the predicted probabilities
 40  Model Comparison        rank the models; pick the candidates for tuning

Output: reports/phase08_evaluation.md, charts/phase08_*.svg, work/evaluation.pkl
Run: backend/.venv/Scripts/python.exe -I ml/pipelines/size_fit_renttherunway/phase08_evaluation.py
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))  # models.py, needed to unpickle the trained models
from pipelines.common import store  # noqa: E402

store.setup()
import numpy as np  # noqa: E402

from common.np_ml import LABELS  # noqa: E402
from pipelines.common import charts, metrics  # noqa: E402
from pipelines.common.report import PhaseReport  # noqa: E402

CH = HERE / "charts"
N_CANDIDATES = 3


def main() -> None:
    d = store.load(HERE, "split")
    trained = store.load(HERE, "trained")
    base = store.load(HERE, "selection")["baselines"]
    rep = PhaseReport(HERE, 8, "RentTheRunway clothing fit", "phase08_evaluation.py")
    yva = d["yva"]
    Y = np.eye(3)[yva]

    rep.step(37)
    res = {}
    for name, t in trained.items():
        pred = (t["proba_va"] * t["decision_weights"]).argmax(axis=1)
        res[name] = metrics.classification(yva, pred, t["proba_va"], LABELS)
        res[name]["regression"] = metrics.regression(Y.ravel(), t["proba_va"].ravel())
        res[name]["cv_mean"] = float(np.mean(t["cv_scores"]))
        res[name]["cv_std"] = float(np.std(t["cv_scores"]))
    rep.text(f"All eight models are scored on the **validation set** ({len(yva):,} rows they never trained on), with "
             "the decision thresholds from Phase 7. The test set stays locked until Phase 10, so choices made here "
             "cannot leak into the final score.")

    rep.step(38)
    order = sorted(res, key=lambda n: -res[n]["f1_macro"])
    rep.table(["Algorithm", "Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)", "F1 (weighted)", "ROC-AUC"],
              [(n, res[n]["accuracy"], res[n]["precision_macro"], res[n]["recall_macro"], res[n]["f1_macro"],
                res[n]["f1_weighted"], res[n]["roc_auc"]) for n in order]
              + [(f"{b} (baseline)", m["accuracy"], m["precision_macro"], m["recall_macro"], m["f1_macro"],
                  m["f1_weighted"], m["roc_auc"]) for b, m in base.items()])
    rep.text("- **Accuracy**: share of rentals predicted correctly. Misleading here (always 'fit' scores 73%).\n"
             "- **Precision** (per class): of the rentals predicted 'small', how many really were small.\n"
             "- **Recall** (per class): of the rentals that really were small, how many the model caught.\n"
             "- **F1**: harmonic mean of precision and recall. **Macro F1** averages the three classes equally and "
             "is the headline metric, because a size advisor is only useful if it catches 'small' and 'large'.\n"
             "- **ROC-AUC**: chance that the model ranks a random positive above a random negative (one class "
             "against the rest, averaged); 0.5 is guessing, 1.0 perfect.")
    best = order[0]
    rep.text(f"Per-class detail for the best model, **{best}**:")
    rep.table(["Class", "Precision", "Recall", "F1", "Support", "ROC-AUC (one vs rest)"],
              [(c, v["precision"], v["recall"], v["f1"], v["support"], res[best]["roc_auc_per_class"][c])
               for c, v in res[best]["per_class"].items()])
    for n in order[:2]:
        slug = n.lower().replace(" ", "_")
        charts.confusion_matrix(res[n]["confusion_matrix"], LABELS, CH / f"phase08_confusion_{slug}.svg",
                                f"Confusion matrix, {n} (validation)")
        rep.image(f"charts/phase08_confusion_{slug}.svg", f"confusion matrix {n}")
    curves = {}
    for n in order[:4]:
        fpr, tpr, auc = metrics.roc_curve(yva == 2, trained[n]["proba_va"][:, 2])
        curves[n] = (fpr, tpr, auc)
    charts.roc_curves(curves, CH / "phase08_roc_large.svg", "ROC curve for 'large' vs rest (validation)")
    rep.image("charts/phase08_roc_large.svg", "ROC curves")

    rep.step(39)
    rep.text("This is a classification task, so MAE, MSE, RMSE and R² do not apply to the class labels. They do "
             "apply to the **predicted probabilities**, compared with the actual outcome written as 0/1 per class. "
             "MSE here is the Brier score, a standard measure of how good probabilities are. (A true regression task, "
             "next-month spend per customer, is evaluated with the same four metrics in "
             "`ml/pipelines/churn_hm/phase08_evaluation.py`.)")
    rep.table(["Algorithm", "MAE", "MSE (Brier)", "RMSE", "R²"],
              [(n, res[n]["regression"]["mae"], res[n]["regression"]["mse"], res[n]["regression"]["rmse"],
                res[n]["regression"]["r2"]) for n in sorted(res, key=lambda n: res[n]["regression"]["mse"])])

    rep.step(40)
    charts.bars(order + ["Best baseline"], [res[n]["f1_macro"] for n in order] + [max(m["f1_macro"] for m in base.values())],
                CH / "phase08_comparison.svg", "Validation macro F1 by algorithm", value_fmt=lambda v: f"{v:.3f}",
                highlight={"Best baseline"})
    rep.image("charts/phase08_comparison.svg", "model comparison")
    rep.table(["Rank", "Algorithm", "Validation macro F1", "5-fold CV macro F1", "ROC-AUC", "Validation log loss"],
              [(i + 1, n, res[n]["f1_macro"], f"{res[n]['cv_mean']:.3f} ± {res[n]['cv_std']:.3f}", res[n]["roc_auc"],
                trained[n]["loss_va"]) for i, n in enumerate(order)])
    cands = order[:N_CANDIDATES]
    bar = max(m["f1_macro"] for m in base.values())
    losers = [n for n in order if res[n]["f1_macro"] <= bar]
    cv_order = sorted(res, key=lambda n: -res[n]["cv_mean"])
    cv_agrees = set(cv_order[:N_CANDIDATES]) == set(cands)
    rep.text(("Every model beats the best baseline (" + f"{bar:.3f}). " if not losers else
              f"{', '.join(losers)} did not beat the best baseline ({bar:.3f}). ")
             + f"The top {N_CANDIDATES} on validation macro F1, **{', '.join(cands)}**, go to hyperparameter tuning "
             "in Phase 9. "
             + ("Cross-validation picks the same top three, so the ranking is not luck of one split." if cv_agrees else
                f"Cross-validation ranks the top three as {', '.join(cv_order[:N_CANDIDATES])}; the differences are "
                "within the fold-to-fold spread, so the validation ranking is used."))
    store.save(HERE, "evaluation", {"results": res, "order": order, "candidates": cands})
    rep.save("phase08_evaluation.md")


if __name__ == "__main__":
    main()
