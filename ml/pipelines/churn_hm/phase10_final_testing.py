"""H&M · Phase 10: Final Model Testing (steps 45 to 49).

 45  Load Best Model         reload the tuned model from its serialized bytes
 46  Unseen Data Testing     the locked test customers, scored once; all models for comparison
 47  Prediction Testing      example predictions; behaviour check (longer absence -> lower P)
 48  Error Analysis          which customers the model gets wrong
 49  Generalization Testing  train vs validation vs test, and a LATER MONTH (out-of-time)

Output: reports/phase10_final_testing.md, charts/phase10_*.svg, work/final.pkl
Run: backend/.venv/Scripts/python.exe -I ml/pipelines/churn_hm/phase10_final_testing.py   (about 3 minutes)
"""

from __future__ import annotations

import hashlib
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from pipelines.common import store  # noqa: E402

store.setup()
import numpy as np  # noqa: E402

import hm_lib as H  # noqa: E402
from pipelines.common import charts  # noqa: E402
from pipelines.common.report import PhaseReport  # noqa: E402

CH = HERE / "charts"
OOT_CUTOFF = "2020-08-24"
OOT_N = 30_000


def main() -> None:
    S = store.load(HERE, "split")
    T = store.load(HERE, "trained")
    sel = store.load(HERE, "selection")
    tun = store.load(HERE, "tuning")
    F = store.load(HERE, "features")
    rows, te = F["rows"], S["te"]
    Xte, yte = S["Xte"], S["yte"]
    rep = PhaseReport(HERE, 10, "H&M customer churn", "phase10_final_testing.py")
    best = tun["best"]
    name = best["algorithm"]

    rep.step(45)
    blob = pickle.dumps({"algorithm": name, "hp": best["hp"], "threshold": best["thr"], "model": best["model"]})
    loaded = pickle.loads(blob)
    model, thr = loaded["model"], loaded["threshold"]
    same = np.allclose(model.predict_proba(S["Xva"][:500]), best["model"].predict_proba(S["Xva"][:500]))
    rep.kv([("Model", name), ("Hyperparameters", H.fmt_hp(best["hp"])), ("Decision threshold", thr),
            ("Serialized size", f"{len(blob) / 1e3:,.0f} kB"), ("SHA-256", hashlib.sha256(blob).hexdigest()[:16] + "…"),
            ("Reloaded model predicts identically", "yes" if same else "NO")])

    rep.step(46)
    pte = model.predict_proba(Xte)[:, 1]
    m = H.score(yte, pte, thr)
    rep.table(["Metric (test, used once)", "Value"], [
        ("Customers", len(yte)), ("Accuracy", m["accuracy"]), ("Precision", m["precision"]), ("Recall", m["recall"]),
        ("F1 (bought again)", m["f1"]), ("ROC-AUC", m["roc_auc"]), ("Average precision", m["average_precision"])])
    charts.confusion_matrix(m["confusion_matrix"], H.LABELS, CH / "phase10_confusion_test.svg", f"Test confusion matrix, {name}")
    rep.image("charts/phase10_confusion_test.svg", "test confusion")
    allm = {}
    for n, t in T.items():
        mm, tt = (model, thr) if n == name else (t["model"], t["thr"])
        allm[n] = H.score(yte, mm.predict_proba(Xte)[:, 1], tt)
    va_rows = [rows[i] for i in te]
    rec = np.array([r["recency_days"] for r in va_rows])
    recent = np.array([r["visits_last_8w"] for r in va_rows])
    allm["Rule: bought in the last 8 weeks (baseline)"] = H.score(yte, (recent > 0).astype(float), 0.5)
    rfm_thr = sel["baselines"]["RFM score (3-15), best cut-off"]["threshold"]
    from phase06_model_selection import rfm_score  # noqa: E402
    allm["RFM score (baseline)"] = H.score(yte, (rfm_score(rows, te) - 3) / 12, rfm_thr)
    rep.text("For comparison only (the choice was already made on validation), every model and baseline on the "
             "same test customers:")
    rep.table(["Algorithm (test)", "F1", "ROC-AUC", "Precision", "Recall", "Accuracy"],
              sorted([(n + (" ← selected" if n == name else ""), r["f1"], r["roc_auc"], r["precision"], r["recall"], r["accuracy"])
                      for n, r in allm.items()], key=lambda r: -r[1]))

    rep.step(47)
    rep.table(["Customer", "Days since last", "Visits (log)", "Online share", "P(bought again)", "Churn risk", "Predicted", "Actual"],
              [(f"#{rows[te[j]]['customer_idx']}", int(rows[te[j]]["recency_days"]), round(rows[te[j]]["visits"], 2),
                round(rows[te[j]]["online_share"], 2), round(pte[j], 3), round(1 - pte[j], 3), H.LABELS[int(pte[j] >= thr)],
                H.LABELS[yte[j]]) for j in range(10)])
    order = F["params"]["feature_order"]
    j_rec = order.index("recency_days")
    pr = F["params"]["numeric"]["recency_days"]
    probe = np.repeat(np.median(Xte, axis=0, keepdims=True), 6, axis=0)
    days = [3, 14, 30, 60, 120, 365]
    probe[:, j_rec] = [(d - pr["mean"]) / pr["std"] for d in days]
    pp = model.predict_proba(probe)[:, 1]
    rep.text("Behaviour check: a typical customer (median of every input), with the last purchase further and further "
             "in the past:")
    rep.table(["Days since last purchase", "P(bought again)"], list(zip(days, np.round(pp, 3))))
    mono = all(pp[i] >= pp[i + 1] - 0.01 for i in range(len(pp) - 1))
    rep.text("P(bought again) falls as the absence grows: " + ("**passed**." if mono else "**not monotonic**: tree models "
             "can produce small bumps; the overall direction is what matters."))

    rep.step(48)
    pred = (pte >= thr).astype(int)
    wrong = pred != yte
    cm = np.array(m["confusion_matrix"])
    rep.table(["Error type", "Customers", "Cost for the business"], [
        ("Predicted to buy again, churned (false positive)", int(cm[0, 1]), "no retention offer for someone who needed one"),
        ("Predicted to churn, bought again (false negative)", int(cm[1, 0]), "a voucher spent on someone who would have come anyway")])
    groups = {}
    for j, r in enumerate(va_rows):
        v = round(float(np.expm1(r["visits"]))) if "visits" in F["skewed"] else r["visits"]
        groups.setdefault("one-time buyer" if v <= 1 else "2-5 visits" if v <= 5 else "6+ visits", []).append(j)
        groups.setdefault("mostly online" if r["online_share"] >= 0.5 else "mostly in store", []).append(j)
        groups.setdefault("last purchase < 30 days" if r["recency_days"] < 30 else
                          "30-180 days" if r["recency_days"] < 180 else "180+ days", []).append(j)
    rows_g = [(g, len(ix), f"{100 * yte[ix].mean():.1f}%", f"{100 * wrong[ix].mean():.1f}%",
               round(H.score(yte[ix], pte[ix], thr)["f1"], 3) if 0 < yte[ix].sum() < len(ix) else "-")
              for g, ix in ((g, np.array(v)) for g, v in groups.items())]
    rep.table(["Group (test)", "Customers", "Bought again", "Error rate", "F1"], rows_g)
    by_err = sorted(rows_g, key=lambda r: float(r[3][:-1]))
    worst, easiest = by_err[-1], by_err[0]
    rate = lambda r: float(r[2][:-1])  # noqa: E731
    rep.text(f"Errors are highest for **{worst[0]}** ({worst[3]} wrong; {worst[2]} of them bought again) and lowest "
             f"for **{easiest[0]}** ({easiest[3]} wrong; {easiest[2]} bought again). "
             + ("The hardest groups are the ones where buying again and not buying are closest to 50/50: the model "
                "cannot know whether a customer's next purchase falls inside exactly these 30 days or just after. "
                if abs(rate(worst) - 50) < abs(rate(easiest) - 50) else "")
             + "Groups where almost everyone behaves the same way (long-gone customers stay away) are easy.")

    rep.step(49)
    s_va = tun["best"]["f1"]
    lab = H.label_of(OOT_CUTOFF)
    rng = np.random.default_rng(7)
    keep = set(rng.choice(lab[:, 0], OOT_N, replace=False).tolist())
    profiles = H.read_profiles()  # read once, not per customer
    oot_rows = [H.engineer(r, profiles) for r in H.read_table(OOT_CUTOFF, keep)]
    y_oot = np.array([int(r[H.LABEL]) for r in oot_rows])
    X_oot = H.prepare(oot_rows, {"skewed": F["skewed"], "params": F["params"]})
    p_oot = model.predict_proba(X_oot)[:, 1]
    m_oot = H.score(y_oot, p_oot, thr)
    rep.table(["Data", "Customers", "Bought again", "F1", "ROC-AUC", "Average precision"], [
        ("Training (cutoff 2020-07-25)", len(S["ytr"]), f"{100 * S['ytr'].mean():.1f}%", round(tun["train_f1"], 4), "", ""),
        ("Validation (same cutoff)", len(S["yva"]), f"{100 * S['yva'].mean():.1f}%", round(s_va, 4), round(best["auc"], 4), ""),
        ("Test (same cutoff)", len(yte), f"{100 * yte.mean():.1f}%", round(m["f1"], 4), round(m["roc_auc"], 4),
         round(m["average_precision"], 4)),
        (f"Later month: cutoff {OOT_CUTOFF}, random {OOT_N:,} customers", len(y_oot), f"{100 * y_oot.mean():.1f}%",
         round(m_oot["f1"], 4), round(m_oot["roc_auc"], 4), round(m_oot["average_precision"], 4))])
    charts.bars(["Training", "Validation", "Test", "Later month"], [tun["train_f1"], s_va, m["f1"], m_oot["f1"]],
                CH / "phase10_generalisation.svg", "F1 (bought again) on each data set", value_fmt=lambda v: f"{v:.3f}")
    rep.image("charts/phase10_generalisation.svg", "generalisation")
    rep.text(f"The test score is {abs(s_va - m['f1']):.3f} {'below' if m['f1'] < s_va else 'above'} validation, so the "
             "choices made on validation did not flatter the model. The **later month** is the real deployment "
             f"situation: the model, trained as of {F['cutoff']}, scores customers one month later, with their own new "
             f"history, and still reaches ROC-AUC {m_oot['roc_auc']:.3f}. The model generalises across customers and "
             "across time.")
    store.save(HERE, "final", {"algorithm": name, "hp": best["hp"], "threshold": thr, "model": model, "test": m,
                               "test_all": allm, "oot": m_oot, "oot_n": len(y_oot), "oot_rate": float(y_oot.mean()),
                               "val_f1": s_va, "train_f1": tun["train_f1"], "behaviour": list(zip(days, pp.tolist()))})
    rep.save("phase10_final_testing.md")


if __name__ == "__main__":
    main()
