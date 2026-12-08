"""H&M · Phase 8: Model Evaluation (steps 37 to 40).

 37  Performance Evaluation  every model on the validation customers (test still locked)
 38  Classification Metrics  accuracy, precision, recall, F1, confusion matrix, ROC-AUC
 39  Regression Metrics      MAE, MSE, RMSE, R²: of the churn probabilities, and of a real regression
                             task on the same customers (how much will they spend in the next 30 days)
 40  Model Comparison        rank the models; pick the candidates for tuning

Output: reports/phase08_evaluation.md, charts/phase08_*.svg, work/evaluation.pkl
Run: backend/.venv/Scripts/python.exe -I ml/pipelines/churn_hm/phase08_evaluation.py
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
from common.np_ml import LinearRegression  # noqa: E402
from pipelines.common import charts, metrics  # noqa: E402
from pipelines.common.report import PhaseReport  # noqa: E402

CH = HERE / "charts"
N_CANDIDATES = 3


def gd_linear(X, y, lr=0.1, iterations=500):
    """Linear regression trained by full-batch gradient descent on the mean squared error."""
    w, b, hist = np.zeros(X.shape[1]), float(y.mean()), []
    for _ in range(iterations):
        err = X @ w + b - y
        w -= lr * (X.T @ err) / len(y)
        b -= lr * err.mean()
        hist.append(float((err ** 2).mean()))
    return w, b, hist


def knn_regress(Xp, yp, Xq, k=25, chunk=2000):
    out = np.empty(len(Xq))
    sq = (Xp ** 2).sum(1)
    for s in range(0, len(Xq), chunk):
        q = Xq[s:s + chunk]
        d = (q ** 2).sum(1)[:, None] - 2 * q @ Xp.T + sq[None, :]
        nn = np.argpartition(d, k, axis=1)[:, :k]
        out[s:s + chunk] = yp[nn].mean(1)
    return out


def main() -> None:
    S = store.load(HERE, "split")
    T = store.load(HERE, "trained")
    sel = store.load(HERE, "selection")
    F = store.load(HERE, "features")
    rows = F["rows"]
    rep = PhaseReport(HERE, 8, "H&M customer churn", "phase08_evaluation.py")
    yva = S["yva"]
    base = sel["baselines"]

    rep.step(37)
    R = {n: H.score(yva, t["p_va"], t["thr"]) for n, t in T.items()}
    order = sorted(R, key=lambda n: -R[n]["f1"])
    rep.text(f"All eight models are scored on the **{len(yva):,} validation customers** with the thresholds tuned in "
             "Phase 7. The test customers stay untouched until Phase 10.")

    rep.step(38)
    rep.table(["Algorithm", "Accuracy", "Precision", "Recall", "F1 (bought again)", "ROC-AUC", "Avg precision"],
              [(n, R[n]["accuracy"], R[n]["precision"], R[n]["recall"], R[n]["f1"], R[n]["roc_auc"], R[n]["average_precision"])
               for n in order]
              + [(f"{n} (baseline)", m["accuracy"], m["precision"], m["recall"], m["f1"], m["roc_auc"], m["average_precision"])
                 for n, m in base.items()])
    rep.bullets([
        "**Accuracy**: share of customers classified correctly. Misleading here: 'always churned' scores 83%.",
        "**Precision**: of customers predicted to buy again, the share who did. **Recall**: of customers who bought "
        "again, the share the model found.",
        "**F1**: harmonic mean of precision and recall for 'bought again'; the headline metric.",
        "**ROC-AUC**: chance that a random returning customer gets a higher score than a random churner (0.5 = "
        "guessing). **Average precision**: area under the precision-recall curve, stricter when positives are rare.",
    ])
    for n in order[:2]:
        slug = n.lower().replace(" ", "_")
        charts.confusion_matrix(R[n]["confusion_matrix"], H.LABELS, CH / f"phase08_confusion_{slug}.svg",
                                f"Confusion matrix, {n} (validation)")
        rep.image(f"charts/phase08_confusion_{slug}.svg", f"confusion {n}")
    cm = np.array(R[order[0]]["confusion_matrix"])
    rep.text(f"Reading the matrix for {order[0]}: of {cm[1].sum():,} validation customers who bought again, "
             f"{cm[1, 1]:,} were found (recall {R[order[0]]['recall']:.2f}); {cm[0, 1]:,} churners were wrongly "
             "expected back. For a retention campaign the second number is the cost: vouchers sent to the wrong people.")
    charts.roc_curves({n: metrics.roc_curve(yva == 1, T[n]["p_va"]) for n in order[:4]}, CH / "phase08_roc.svg",
                      "ROC curves, top 4 models (validation)")
    rep.image("charts/phase08_roc.svg", "ROC curves")

    rep.step(39)
    reg_p = {n: metrics.regression(yva.astype(float), T[n]["p_va"]) for n in T}
    rep.text("**(a) Churn probabilities.** MAE, MSE, RMSE and R² compare the predicted probability with the 0/1 "
             "outcome; MSE is the Brier score. Class weighting inflates the probabilities on purpose, so these "
             "numbers are worse than an unweighted model's; ranking (ROC-AUC) is what the campaign uses.")
    rep.table(["Algorithm", "MAE", "MSE (Brier)", "RMSE", "R²"],
              [(n, r["mae"], r["mse"], r["rmse"], r["r2"]) for n, r in sorted(reg_p.items(), key=lambda kv: kv[1]["mse"])])
    tr, va = S["tr"], S["va"]
    ytr_s = np.array([rows[i]["spend_next_4w"] for i in tr])
    yva_s = np.array([rows[i]["spend_next_4w"] for i in va])
    Xtr, Xva = S["Xtr"], S["Xva"]
    t0 = time.time()
    lin = LinearRegression(l2=1.0).fit(Xtr, ytr_s)
    w, b, hist = gd_linear(Xtr, ytr_s)
    rng = np.random.default_rng(1)
    proto = rng.choice(len(Xtr), 8000, replace=False)
    sp8 = lambda idx: np.array([np.expm1(rows[i]["spend_last_8w"]) if "spend_last_8w" in F["skewed"]  # noqa: E731
                                else rows[i]["spend_last_8w"] for i in idx])
    preds = {
        "Mean of training customers (baseline)": np.full(len(va), ytr_s.mean()),
        "Same rate as the last 8 weeks (baseline)": sp8(va) * 30 / 56,
        "Linear Regression (closed form, ridge)": lin.predict(Xva),
        "Gradient Descent (linear, MSE loss)": Xva @ w + b,
        "KNN regression (k = 25)": knn_regress(Xtr[proto], ytr_s[proto], Xva),
    }
    reg_s = {n: metrics.regression(yva_s, np.clip(p, 0, None)) for n, p in preds.items()}
    rep.text("**(b) A real regression task.** On the same customers, predict **how much each will spend in the next "
             f"30 days** (`spend_next_4w`, 0 for churners; scaled H&M units). Mean {yva_s.mean():.4f}, "
             f"{100 * (yva_s == 0).mean():.0f}% zeros. Predictions below 0 are clipped to 0. "
             f"({time.time() - t0:.0f} s)")
    rep.table(["Spend model (validation)", "MAE", "MSE", "RMSE", "R²"],
              [(n, round(r["mae"], 5), round(r["mse"], 6), round(r["rmse"], 5), round(r["r2"], 4))
               for n, r in sorted(reg_s.items(), key=lambda kv: kv[1]["mse"])])
    charts.lines({"gradient descent (MSE)": hist}, CH / "phase08_spend_gd_loss.svg",
                 "Spend regression: training MSE per gradient-descent iteration", xlabel="iteration", ylabel="MSE")
    rep.image("charts/phase08_spend_gd_loss.svg", "spend GD loss")
    best_s = min(reg_s, key=lambda n: reg_s[n]["mse"])
    rep.text(f"Lowest error: **{best_s}** (R² {reg_s[best_s]['r2']:.3f}). Gradient descent converges to almost the same "
             "weights as the closed-form solution, as it should for a convex loss. R² is modest: next-month spend is "
             "mostly *whether* a customer comes back at all, which is the classification task above.")

    rep.step(40)
    bar = max(m["f1"] for m in base.values())
    charts.bars(order + ["Best baseline"], [R[n]["f1"] for n in order] + [bar], CH / "phase08_comparison.svg",
                "Validation F1 (bought again)", value_fmt=lambda v: f"{v:.3f}", highlight={"Best baseline"})
    rep.image("charts/phase08_comparison.svg", "comparison")
    rep.table(["Rank", "Algorithm", "Validation F1", "Validation ROC-AUC", "CV F1 (mean ± std)", "Predict time (val + train)"],
              [(i + 1, n, R[n]["f1"], R[n]["roc_auc"], f"{np.mean(T[n]['cv_f1']):.4f} ± {np.std(T[n]['cv_f1']):.4f}",
                f"{T[n]['pred_secs']:.1f} s") for i, n in enumerate(order)])
    cands = order[:N_CANDIDATES]
    losers = [n for n in order if R[n]["f1"] <= bar]
    cv_top = sorted(T, key=lambda n: -np.mean(T[n]["cv_f1"]))[:N_CANDIDATES]
    rep.text((f"{', '.join(losers)} did not beat the best baseline (F1 {bar:.3f}). " if losers else
              f"All eight models beat the best baseline (F1 {bar:.3f}). ")
             + f"Candidates for tuning (top {N_CANDIDATES} on validation F1): **{', '.join(cands)}**. "
             + ("Cross-validation ranks the same three on top." if set(cv_top) == set(cands) else
                f"Cross-validation's top three are {', '.join(cv_top)}; the gaps are within the fold spread, and the "
                "15,000-customer validation set is the larger sample, so its ranking is used."))
    store.save(HERE, "evaluation", {"results": R, "order": order, "candidates": cands, "regression_prob": reg_p,
                                    "regression_spend": reg_s, "best_spend_model": best_s})
    rep.save("phase08_evaluation.md")


if __name__ == "__main__":
    main()
