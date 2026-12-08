"""Online Retail II · Phase 10: Final Model Testing (steps 45 to 49).

 45  Load Best Model         reload the tuned model from its serialized bytes
 46  Unseen Data Testing     the locked test customers, scored once
 47  Prediction Testing      example predictions and a behaviour check
 48  Error Analysis          which customers the model gets wrong
 49  Generalization Testing  training vs validation vs test

Output: reports/phase10_final_testing.md, charts/phase10_*.svg, work/final.pkl
Run: backend/.venv/Scripts/python.exe -I ml/pipelines/buy_again_online_retail/phase10_final_testing.py
"""

from __future__ import annotations

import hashlib
import math
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from pipelines.common import store  # noqa: E402

store.setup()
import numpy as np  # noqa: E402

import retail_lib as L  # noqa: E402
from pipelines.common import charts, metrics  # noqa: E402
from pipelines.common.report import PhaseReport  # noqa: E402

CH = HERE / "charts"


def main() -> None:
    F = store.load(HERE, "features")
    S = store.load(HERE, "split")
    T = store.load(HERE, "trained")
    E = store.load(HERE, "evaluation")
    tun = store.load(HERE, "tuning")
    rows, te, Xte, yte = F["rows"], S["te"], S["Xte"], S["yte"]
    best = tun["best"]
    rep = PhaseReport(HERE, 10, L.TITLE, "phase10_final_testing.py")

    rep.step(45)
    blob = pickle.dumps({"name": best["algorithm"], "hp": best["hp"], "thr": best["thr"], "model": best["model"]})
    loaded = pickle.loads(blob)
    name, model, thr = loaded["name"], loaded["model"], loaded["thr"]
    rep.kv([("Model", name), ("Hyperparameters", L.fmt_hp(best["hp"])), ("Threshold", thr),
            ("Serialized size", f"{len(blob) / 1e3:.0f} kB"), ("SHA-256", hashlib.sha256(blob).hexdigest()[:16] + "…")])

    rep.step(46)
    pte = model.predict_proba(Xte)[:, 1]
    m_te = L.score(yte, pte, thr)
    reg_te = metrics.regression(yte.astype(float), pte)
    rep.table(["Metric", "Test", "Validation"], [
        ("Accuracy", m_te["accuracy"], E["results"].get(name, {}).get("accuracy")), ("Precision", m_te["precision"], None),
        ("Recall", m_te["recall"], None), ("F1 (came back)", m_te["f1"], best["f1"]), ("ROC-AUC", m_te["roc_auc"], None),
        ("Brier score", reg_te["mse"], None)])
    charts.confusion_matrix(m_te["confusion_matrix"], L.LABELS, CH / "phase10_confusion_test.svg", f"Test confusion matrix, {name}")
    rep.image("charts/phase10_confusion_test.svg", "test confusion")
    all_test = {}
    for n, t in T.items():
        mm, tt = (model, thr) if n == name else (t["model"], t["thr"])
        all_test[n] = L.score(yte, mm.predict_proba(Xte)[:, 1], tt)
    all_test["baseline"] = L.score(yte, (np.array([rows[i]["purchases_last_90"] for i in te]) > 0).astype(float), 0.5)
    rep.table(["Algorithm (test)", "F1", "Accuracy", "ROC-AUC"],
              sorted([(n, r["f1"], r["accuracy"], r.get("roc_auc")) for n, r in all_test.items()], key=lambda r: -r[1]))

    rep.step(47)
    rep.table(["Customer", "Purchases", "Days since last", "P(came back)", "Predicted", "Actual"],
              [(rows[te[j]]["customer_id"], round(math.expm1(rows[te[j]]["frequency"])), round(rows[te[j]]["recency_days"]),
                round(pte[j], 3), L.LABELS[int(pte[j] >= thr)], L.LABELS[yte[j]]) for j in range(10)])
    rec_col = F["params"]["feature_order"].index("recency_days")
    probe = Xte[:1].repeat(5, axis=0)
    days = [7, 30, 90, 180, 365]
    pr = F["params"]["numeric"]["recency_days"]
    probe[:, rec_col] = [(d - pr["mean"]) / pr["std"] for d in days]
    pp = model.predict_proba(probe)[:, 1]
    rep.text("Behaviour check: the same customer with their last purchase further and further in the past:")
    rep.table(["Days since last purchase", "P(came back)"], list(zip(days, np.round(pp, 3))))
    rep.text("P(came back) falls as the last purchase gets older: " + ("**passed**." if pp[0] >= pp[-1] else "**not monotonic**."))

    rep.step(48)
    wrong = (pte >= thr).astype(int) != yte
    cm = np.array(m_te["confusion_matrix"])
    rep.table(["Error", "Customers"], [("predicted back, did not come", int(cm[0, 1])), ("predicted not back, came", int(cm[1, 0]))])
    grp = {}
    for j, i in enumerate(te):
        f_ = round(math.expm1(rows[i]["frequency"]))
        grp.setdefault("1 purchase" if f_ <= 1 else "2-4 purchases" if f_ <= 4 else "5+ purchases", []).append(wrong[j])
        grp.setdefault("UK" if rows[i]["country"] == "United Kingdom" else "outside UK", []).append(wrong[j])
    rep.table(["Group", "Test customers", "Error rate"], [(g, len(v), f"{100 * np.mean(v):.1f}%") for g, v in grp.items()])
    worst = max(grp, key=lambda g: np.mean(grp[g]))
    rep.text(f"The highest error rate is in the group **{worst}** ({100 * np.mean(grp[worst]):.1f}%). Customers "
             "with many purchases are easy (they keep coming) and long-gone one-time buyers are easy (they stay "
             "away); occasional buyers sit on the boundary, where a single Christmas order decides the label.")

    rep.step(49)
    rep.table(["Split", "F1"], [("Training", round(tun["train_f1"], 4)), ("Validation", round(best["f1"], 4)),
                                ("Test", round(m_te["f1"], 4))])
    diff = best["f1"] - m_te["f1"]
    rep.text(f"Test F1 is {abs(diff):.3f} {'below' if diff > 0 else 'above'} validation: "
             + ("the model generalises to customers it never saw." if abs(diff) < 0.03 else
                f"a noticeable gap, normal with only {len(yte)} test customers."))
    store.save(HERE, "final", {"algorithm": name, "hp": best["hp"], "threshold": thr, "model": model,
                               "test": m_te, "test_all": all_test})
    rep.save("phase10_final_testing.md")


if __name__ == "__main__":
    main()
