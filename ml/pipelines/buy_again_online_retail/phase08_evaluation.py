"""Online Retail II · Phase 8: Model Evaluation (steps 37 to 40).

 37  Performance Evaluation  every model on the validation customers
 38  Classification Metrics  accuracy, precision, recall, F1, confusion matrix, ROC-AUC
 39  Regression Metrics      MAE, MSE, RMSE, R² of the predicted probabilities
 40  Model Comparison        rank the models; pick the candidates for tuning

Output: reports/phase08_evaluation.md, charts/phase08_*.svg, work/evaluation.pkl
Run: backend/.venv/Scripts/python.exe -I ml/pipelines/buy_again_online_retail/phase08_evaluation.py
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from pipelines.common import store  # noqa: E402

store.setup()

import retail_lib as L  # noqa: E402
from pipelines.common import charts, metrics  # noqa: E402
from pipelines.common.report import PhaseReport  # noqa: E402

CH = HERE / "charts"
N_CANDIDATES = 3


def main() -> None:
    S = store.load(HERE, "split")
    T = store.load(HERE, "trained")
    sel = store.load(HERE, "selection")
    yva, base_m, bar = S["yva"], sel["baselines"], sel["bar"]
    rep = PhaseReport(HERE, 8, L.TITLE, "phase08_evaluation.py")

    rep.step(37)
    R = {n: L.score(yva, t["p_va"], t["thr"]) for n, t in T.items()}
    order = sorted(R, key=lambda n: -R[n]["f1"])
    rep.text("Every model scored on the validation customers with its tuned threshold.")

    rep.step(38)
    rep.table(["Algorithm", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"],
              [(n, R[n]["accuracy"], R[n]["precision"], R[n]["recall"], R[n]["f1"], R[n]["roc_auc"]) for n in order]
              + [(f"{n} (baseline)", m["accuracy"], m["precision"], m["recall"], m["f1"], m.get("roc_auc"))
                 for n, m in base_m.items()])
    charts.confusion_matrix(R[order[0]]["confusion_matrix"], L.LABELS, CH / "phase08_confusion.svg",
                            f"Confusion matrix, {order[0]} (validation)")
    rep.image("charts/phase08_confusion.svg", "confusion matrix")
    charts.roc_curves({n: metrics.roc_curve(yva == 1, T[n]["p_va"]) for n in order[:4]}, CH / "phase08_roc.svg",
                      "ROC curves (validation)")
    rep.image("charts/phase08_roc.svg", "ROC curves")
    rep.text("Precision: of customers predicted to come back, the share who did. Recall: of customers who came "
             "back, the share found. ROC-AUC: probability that a random returning customer gets a higher score "
             "than a random non-returning one (0.5 = guessing).")

    rep.step(39)
    reg = {n: metrics.regression(yva.astype(float), T[n]["p_va"]) for n in T}
    rep.table(["Algorithm", "MAE", "MSE (Brier)", "RMSE", "R²"],
              [(n, r["mae"], r["mse"], r["rmse"], r["r2"]) for n, r in sorted(reg.items(), key=lambda kv: kv[1]["mse"])])
    rep.text("MAE, MSE, RMSE and R² compare the predicted probability with the 0/1 outcome; MSE is the Brier score "
             "(lower = better-calibrated probabilities).")

    rep.step(40)
    charts.bars(order + ["Best baseline"], [R[n]["f1"] for n in order] + [bar], CH / "phase08_comparison.svg",
                "Validation F1 (came back) by algorithm", value_fmt=lambda v: f"{v:.3f}", highlight={"Best baseline"})
    rep.image("charts/phase08_comparison.svg", "comparison")
    cands = order[:N_CANDIDATES]
    beat = [n for n in order if R[n]["f1"] > bar]
    rep.text(f"{len(beat)} of 8 algorithms beat the best baseline. Candidates for tuning: **{', '.join(cands)}**.")
    store.save(HERE, "evaluation", {"results": R, "order": order, "candidates": cands})
    rep.save("phase08_evaluation.md")


if __name__ == "__main__":
    main()
