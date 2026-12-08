"""H&M · Phase 11: Model Saving & Deployment (steps 50 to 55).

 50  Model Serialization            artifacts/churn_model.pkl, reloaded and checked
 51  Preprocessing Pipeline Saving  artifacts/churn_preprocessing.json (logs, medians, scaling, one-hot)
 52  API Integration                backend/app/services/hm_churn.py; GET /api/ai/hm-churn-pipeline,
                                    POST /api/ai/hm-churn-predict; tested in-process against the pipeline
 53  Frontend Integration           admin console: Models page card and the ML Analytics churn panel
                                    (today's 1.37 M customers scored, risk bands, contact list, drivers)
 54  Real-World Input Testing       hand-written customers, blanks, unknown categories
 55  Monitoring                     drift reference (PSI) and alert thresholds

Output: reports/phase11_deployment.md, artifacts/
Run: backend/.venv/Scripts/python.exe -I ml/pipelines/churn_hm/phase11_deployment.py
"""

from __future__ import annotations

import importlib
import json
import pickle
import sys
import urllib.request
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from pipelines.common import store  # noqa: E402

store.setup()
import numpy as np  # noqa: E402

import hm_lib as H  # noqa: E402
from pipelines.common.metrics import psi, psi_reference  # noqa: E402
from pipelines.common.report import PhaseReport  # noqa: E402

ART = HERE / "artifacts"
MONITOR = ["recency_days", "visits", "spend", "online_share", "visits_last_8w"]


def raw_row(r: dict, skewed) -> dict:
    """Undo the log transform of Phase 4: the customer as the API would receive it."""
    # round: expm1(log1p(3)) is 2.9999999996, which can land on the wrong side of a bin edge
    out = {k: (round(float(np.expm1(r[k])), 6) if k in skewed and r[k] is not None else r[k]) for k in H.BASE_NUMERIC}
    out.update({k: r[k] for k in H.CATEGORICAL})
    return out


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_platt(p, y) -> tuple[float, float]:
    """Platt scaling: P(true) = sigmoid(a * logit(p) + b), fitted by Newton's method on held-out customers.
    Needed because the model was trained with balanced class weights, which pushes every score up."""
    z, a, b = _logit(p), 1.0, 0.0
    for _ in range(50):
        q = 1 / (1 + np.exp(-(a * z + b)))
        g = np.array([((q - y) * z).sum(), (q - y).sum()])
        w = q * (1 - q)
        Hm = np.array([[(w * z * z).sum(), (w * z).sum()], [(w * z).sum(), w.sum()]]) + 1e-9 * np.eye(2)
        a, b = np.array([a, b]) - np.linalg.solve(Hm, g)
    return float(a), float(b)


def calibrate(p, ab):
    return 1 / (1 + np.exp(-(ab[0] * _logit(p) + ab[1])))


def score_today(model, F, ab) -> dict:
    """Score every customer at the last day of the data (no outcome yet) with the SAVED model and
    preprocessing, and build what the admin's churn panel shows: risk bands and who to contact first."""
    profiles = H.read_profiles()
    pre = {"skewed": F["skewed"], "params": F["params"]}
    parts = {k: [] for k in ("p", "idx", "recency", "visits", "spend")}
    for chunk in H.iter_table(H.TODAY):
        rows = [H.engineer(r, profiles) for r in chunk]
        parts["p"].append(model.predict_proba(H.prepare(rows, pre))[:, 1])
        for key, col in (("idx", "customer_idx"), ("recency", "recency_days"), ("visits", "visits"), ("spend", "spend")):
            parts[key].append(np.array([r[col] for r in chunk], dtype=float))
    p, idx, rec, vis, spend = (np.concatenate(parts[k]) for k in ("p", "idx", "recency", "visits", "spend"))
    p = calibrate(p, ab)
    risk = 1 - p

    seg = json.loads((store.ML / "models" / "customer_rfm_segments" / "artifacts" / "customer_segments.json")
                     .read_text(encoding="utf-8"))
    Z = (np.column_stack([np.log1p(rec), np.log1p(vis), np.log1p(spend * 100)])
         - np.array(seg["scaler"]["mean"])) / np.array(seg["scaler"]["std"])
    C = np.array(seg["centroids_z"])
    seg_id = np.concatenate([((Z[i:i + 100_000, None, :] - C[None]) ** 2).sum(2).argmin(1)
                             for i in range(0, len(Z), 100_000)])
    seg_names = [s["name"] for s in seg["segments"]]

    bands = []
    for lo, hi, name in [(0, 0.5, "low"), (0.5, 0.8, "medium"), (0.8, 0.95, "high"), (0.95, 1.01, "very high")]:
        m = (risk >= lo) & (risk < hi)
        bands.append({"band": name, "risk_from": lo, "risk_to": min(hi, 1.0), "customers": int(m.sum()),
                      "pct": round(100 * float(m.mean()), 1), "pct_spend": round(100 * spend[m].sum() / spend.sum(), 1)})
    valuable = (spend >= np.percentile(spend, 90)) & (rec <= 120)
    cand = np.flatnonzero(valuable)
    first = cand[np.argsort(-risk[cand])][:20]
    contact = [{"customer": f"customer #{int(idx[i])}", "segment": seg_names[int(seg_id[i])],
                "days_since_last_purchase": int(rec[i]), "shopping_days": int(vis[i]),
                "spend": round(float(spend[i]), 4), "return_chance": round(float(p[i]), 4)} for i in first]
    return {"cutoff": H.TODAY, "customers": int(len(p)), "risk_bands": bands,
            "valuable_high_risk": int((valuable & (risk >= 0.8)).sum()),
            "valuable_definition": "top 10% by spend and bought in the last 120 days", "contact_list": contact}


def drivers(model, F, S) -> dict:
    """Permutation importance of the served model on the test customers: how much ROC-AUC drops when one
    feature's values are shuffled (a one-hot group is shuffled together). Works for any model, trees included."""
    from pipelines.common import metrics
    X, y = S["Xte"], S["yte"]
    auc = lambda M: metrics.roc_curve(y == 1, model.predict_proba(M)[:, 1])[2]  # noqa: E731
    base = auc(X)
    order = F["params"]["feature_order"]
    groups = {f: [order.index(f)] for f in F["params"]["numeric_order"]}
    for c in F["params"]["categorical_order"]:
        groups[c] = [j for j, f in enumerate(order) if f.startswith(c + "=")]
    rng = np.random.default_rng(42)
    out = {}
    for name, cols in groups.items():
        Xp = X.copy()
        Xp[:, cols] = X[rng.permutation(len(X))][:, cols]
        out[name] = round(base - auc(Xp), 4)
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def main() -> None:
    F = store.load(HERE, "features")
    S = store.load(HERE, "split")
    E = store.load(HERE, "evaluation")
    fin = store.load(HERE, "final")
    rows, tr, te = F["rows"], S["tr"], S["te"]
    name, model, thr = fin["algorithm"], fin["model"], fin["threshold"]
    rep = PhaseReport(HERE, 11, "H&M customer churn", "phase11_deployment.py")
    ART.mkdir(parents=True, exist_ok=True)

    rep.step(50)
    with open(ART / "churn_model.pkl", "wb") as f:
        pickle.dump({"algorithm": name, "hp": fin["hp"], "threshold": thr, "model": model}, f)
    with open(ART / "churn_model.pkl", "rb") as f:
        back = pickle.load(f)
    same = np.allclose(back["model"].predict_proba(S["Xte"]), model.predict_proba(S["Xte"]))
    rep.kv([("File", "artifacts/churn_model.pkl"), ("Size", f"{(ART / 'churn_model.pkl').stat().st_size / 1e3:,.0f} kB"),
            ("Contents", "algorithm, hyperparameters, decision threshold, fitted model"),
            ("Reloaded copy predicts identically on all test customers", "yes" if same else "NO")])
    rep.text("Python's pickle stores the fitted model object (tree splits / weights) exactly; `joblib`, the usual "
             "choice, is blocked on this machine, and pickle is what joblib uses underneath.")

    rep.step(51)
    raw_tr = [raw_row(rows[i], F["skewed"]) for i in tr]
    raw_medians = {k: float(np.median([r[k] for r in raw_tr if r[k] is not None])) for k in H.BASE_NUMERIC}
    pre = {"params": F["params"], "skewed": F["skewed"], "raw_medians": raw_medians, "cutoff": F["cutoff"],
           "labels": H.LABELS, "engineered": H.ENGINEERED, "dropped": F["dropped"],
           "inputs": H.BASE_NUMERIC + H.CATEGORICAL}
    store.save_json(ART / "churn_preprocessing.json", pre)
    rep.table(["Saved preprocessing", "Value"], [
        ("Raw inputs the API accepts", ", ".join(pre["inputs"])),
        ("Engineered features", ", ".join(H.ENGINEERED)),
        ("log(1 + x) applied to", ", ".join(F["skewed"])),
        ("Dropped in feature selection", ", ".join(F["dropped"]) or "none"),
        ("Model columns (after one-hot)", F["params"]["n_features"]),
        ("Scaling", "training mean and std per numeric feature"),
        ("Blanks", "training median (raw scale for inputs, transformed scale inside the model)")])
    rep.text("A model is only as good as the preprocessing in front of it: a customer scored with different medians "
             "or without the log transform would get a wrong probability. Every number learned in Phase 4 is saved "
             "next to the model, and the API uses the same code (`hm_lib.prepare`).")

    rep.step(52)
    sys.path.insert(0, str(store.ROOT))
    svc = importlib.import_module("backend.app.services.hm_churn")
    svc._load.cache_clear()
    pte = model.predict_proba(S["Xte"])[:, 1]
    k = 300
    api_p = np.array([svc.predict(raw_row(rows[i], F["skewed"]))["p_buys_again"] for i in te[:k]])
    diff = float(np.abs(api_p - pte[:k]).max())
    rep.table(["API test (in-process)", "Value"], [
        ("Test customers sent through the service", k), ("Largest difference from the pipeline's probability", f"{diff:.5f}"),
        ("Same decision for every customer", "yes" if ((api_p >= thr) == (pte[:k] >= thr)).all() else "NO")])
    rep.text("The service receives a customer as plain numbers (raw scale, as a client would send them), runs the "
             "saved preprocessing and the saved model, and returns P(buys again), the churn risk and the decision. "
             "Differences are only the 4-decimal rounding of the response.")
    http = "skipped (backend not running)"
    try:
        req = urllib.request.Request("http://127.0.0.1:8001/api/ai/hm-churn-predict", method="POST",
                                     data=json.dumps(raw_row(rows[te[0]], F["skewed"])).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as r:
            got = json.loads(r.read())
        http = f"HTTP 200, p_buys_again {got.get('p_buys_again')} (pipeline {pte[0]:.4f})"
    except Exception as e:  # noqa: BLE001
        http = f"skipped ({type(e).__name__}); restart the backend to load the new endpoint"
    rep.kv([("Endpoints", "GET /api/ai/hm-churn-pipeline (summary), POST /api/ai/hm-churn-predict (one customer)"),
            ("Live HTTP test", http)])

    rep.step(53)
    ab = fit_platt(model.predict_proba(S["Xva"])[:, 1], S["yva"])
    pc = calibrate(pte, ab)
    yte = S["yte"]
    rep.table(["Calibration on the test customers", "Raw model", "After Platt scaling"], [
        ("Average P(buys again)", f"{pte.mean():.3f}", f"{pc.mean():.3f}"),
        ("Share who actually bought again", f"{yte.mean():.3f}", f"{yte.mean():.3f}"),
        ("Brier score (lower is better)", f"{np.mean((pte - yte) ** 2):.4f}", f"{np.mean((pc - yte) ** 2):.4f}")])
    rep.text("The model was trained with balanced class weights (Phase 7), which helps it find returners but pushes "
             "every probability up. For the admin's risk numbers the scores are calibrated with **Platt scaling**, "
             f"fitted on the validation customers (a = {ab[0]:.3f}, b = {ab[1]:.3f}). Ranking and the decision "
             "threshold are unchanged; only the probabilities shown as 'chance to return' are corrected.")
    today = score_today(model, F, ab)
    imp = drivers(model, F, S)
    rep.text("Two places in the admin console read `artifacts/churn_model.json`, so rerunning the pipeline updates both:")
    rep.bullets([
        "**Models** page, card **'H&M churn (11-phase pipeline)'** (`backend/app/services/models_overview.py`): "
        "algorithm, test F1 and ROC-AUC against the best baseline, the later-month check.",
        "**ML Analytics** page, churn panel (`src/admin/ChurnPanel.tsx`, `GET /api/ai/hm-churn-pipeline`): every "
        "method on the test customers, what drives the prediction, and today's customers by risk with a contact list.",
    ])
    rep.table(["Customers scored today", "Value"], [
        ("Cutoff (last day of the data, outcome not known yet)", today["cutoff"]),
        ("Customers scored with the saved model", f"{today['customers']:,}"),
        *[(f"Churn risk {b['band']} ({b['risk_from']:.0%} to {b['risk_to']:.0%})",
           f"{b['customers']:,} ({b['pct']}% of customers, {b['pct_spend']}% of past spend)") for b in today["risk_bands"]],
        (f"Valuable ({today['valuable_definition']}) with risk 80%+", f"{today['valuable_high_risk']:,}")])
    rep.table(["Feature (shuffled on the test customers)", "ROC-AUC lost"], list(imp.items())[:8])
    rep.text("Permutation importance: the bigger the drop when a feature is shuffled, the more the model relies on it.")

    rep.step(54)
    cases = [
        ("Loyal online regular", {"age": 29, "club_member_status": "ACTIVE", "fashion_news_frequency": "Regularly",
                                  "active_flag": 1, "club_active": 1, "fashion_news": 1, "age_missing": 0,
                                  "recency_days": 6, "tenure_days": 650, "visits": 45, "units": 160, "spend": 4.5,
                                  "avg_units_per_visit": 3.6, "avg_price": 0.028, "online_share": 0.9,
                                  "visits_last_8w": 5, "spend_last_8w": 0.6}),
        ("One-time buyer a year ago", {"age": 41, "club_member_status": "ACTIVE", "fashion_news_frequency": "NONE",
                                       "active_flag": 0, "club_active": 1, "fashion_news": 0, "age_missing": 0,
                                       "recency_days": 380, "tenure_days": 380, "visits": 1, "units": 2, "spend": 0.05,
                                       "avg_units_per_visit": 2, "avg_price": 0.025, "online_share": 0,
                                       "visits_last_8w": 0, "spend_last_8w": 0}),
        ("Only recency and visits known", {"recency_days": 20, "visits": 4}),
        ("Unknown club status 'VIP'", {"club_member_status": "VIP", "recency_days": 60, "visits": 8, "tenure_days": 500}),
        ("Text and empty values", {"age": "", "recency_days": "15", "visits": "3", "spend": None}),
    ]
    out = []
    for lab, c in cases:
        try:
            r = svc.predict(c)
            out.append((lab, r["p_buys_again"], r["churn_risk"], r["prediction"], len(r["filled_with_median"]), "ok"))
        except Exception as e:  # noqa: BLE001
            out.append((lab, "-", "-", "-", "-", f"ERROR {type(e).__name__}: {e}"))
    rep.table(["Input", "P(buys again)", "Churn risk", "Decision", "Fields filled", "Result"], out)
    ok = all(o[-1] == "ok" for o in out)
    order_ok = out[0][1] != "-" and out[1][1] != "-" and out[0][1] > out[1][1]
    rep.text(("Every input was handled: " if ok else "Some inputs FAILED: ")
             + "missing fields take the training median, numbers sent as text are converted, and an unknown category "
               "falls into the 'other' column. "
             + ("The loyal regular scores far above the lapsed one-time buyer, as it should." if order_ok else
                "WARNING: the loyal customer did not score above the lapsed one."))

    rep.step(55)
    ref = {}
    for kf in MONITOR:
        ref[kf] = psi_reference([r[kf] for r in raw_tr])
    raw_te = [raw_row(rows[i], F["skewed"]) for i in te]
    lab = H.label_of("2020-08-24")
    keep = set(np.random.default_rng(7).choice(lab[:, 0], 30_000, replace=False).tolist())
    later = H.read_table("2020-08-24", keep)
    rep.table(["Feature", "PSI test vs training", "PSI later month vs training"],
              [(kf, round(psi(r["edges"], r["share"], np.array([x[kf] for x in raw_te])), 4),
                round(psi(r["edges"], r["share"], np.array([x[kf] for x in later])), 4)) for kf, r in ref.items()])
    alert = round(fin["test"]["f1"] - 0.05, 4)
    store.save_json(ART / "churn_monitoring_reference.json",
                    {"features": ref, "test_f1": round(fin["test"]["f1"], 4), "alert_if_f1_below": alert,
                     "psi_retrain_above": 0.25})
    rep.bullets([
        "**Population Stability Index** compares each month's customers with the training customers, bin by bin "
        "(deciles of training). PSI < 0.1 stable, 0.1 to 0.25 watch, > 0.25 retrain. The reference bins are in "
        "`artifacts/churn_monitoring_reference.json`.",
        f"**Outcome check**: 30 days after scoring, the true label is known; alert if F1 drops below {alert} "
        "(test F1 − 0.05).",
        "**Retrain**: move the cutoff forward (`ml/data_cleaning/hm/step4_customer_features.py <date>`), rerun phases 4 "
        "to 11; the API reloads the new files on restart.",
    ])

    bm = lambda m: {k: round(float(m[k]), 4) for k in ("accuracy", "precision", "recall", "f1", "roc_auc", "average_precision")}  # noqa: E731
    keyed = lambda n: n.lower().split(" (")[0].replace(" ", "_").replace(":", "")  # noqa: E731
    best_base = max((n for n in fin["test_all"] if "baseline" in n), key=lambda n: fin["test_all"][n]["f1"])
    summary = {
        "task": "will the customer buy again in the 30 days after the cutoff (churn = no)",
        "dataset": "H&M Personalized Fashion Recommendations (Kaggle), cleaned by ml/data_cleaning",
        "pipeline": "ml/pipelines/churn_hm (phases 1-11, one file per phase)",
        "cutoff": F["cutoff"], "horizon_days": 30,
        "customers_full": F["n_full"], "customers_sample": len(F["y"]), "test_customers": int(len(te)),
        "bought_again_share": round(float(F["y"].mean()), 4),
        "model": name, "threshold": thr, "hyperparameters": fin["hp"],
        "metrics_test": bm(fin["test"]),
        "metrics_later_month": {**bm(fin["oot"]), "cutoff": "2020-08-24", "customers": fin["oot_n"],
                                "bought_again_share": round(fin["oot_rate"], 4)},
        "best_baseline": best_base, "metrics_baseline": bm(fin["test_all"][best_base]),
        "comparison_test": {keyed(n): bm(m) for n, m in fin["test_all"].items()},
        "feature_importance": imp,
        "calibration": {"method": "Platt scaling on validation", "a": round(ab[0], 4), "b": round(ab[1], 4),
                        "brier_test_raw": round(float(np.mean((pte - yte) ** 2)), 4),
                        "brier_test_calibrated": round(float(np.mean((pc - yte) ** 2)), 4)},
        "today": today,
        "spend_regression_validation":{k: {kk: round(vv, 6) for kk, vv in v.items()} for k, v in E["regression_spend"].items()},
        "api": {"summary": "GET /api/ai/hm-churn-pipeline", "predict": "POST /api/ai/hm-churn-predict",
                "max_diff_vs_pipeline": round(diff, 6)},
        "trained_at": date.today().isoformat(),
    }
    store.save_json(ART / "churn_model.json", summary)
    rep.save("phase11_deployment.md")


if __name__ == "__main__":
    main()
