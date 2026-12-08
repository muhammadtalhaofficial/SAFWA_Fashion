"""Online Retail II · Phase 11: Model Saving & Deployment (steps 50 to 55).

 50  Model Serialization            artifacts/repeat_model.pkl, reloaded and checked
 51  Preprocessing Pipeline Saving  artifacts/repeat_preprocessing.json
 52  API Integration                backend/app/services/retail_repeat.py, GET /api/ai/retail-repeat-model
 53  Frontend Integration           admin console, Models page card
 54  Real-World Input Testing       hand-written customers, blanks, unknown country
 55  Monitoring                     drift reference (PSI) and alert thresholds

Output: reports/phase11_deployment.md, artifacts/
Run: backend/.venv/Scripts/python.exe -I ml/pipelines/buy_again_online_retail/phase11_deployment.py
"""

from __future__ import annotations

import importlib
import math
import pickle
import sys
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from pipelines.common import store  # noqa: E402

store.setup()
import numpy as np  # noqa: E402

import retail_lib as L  # noqa: E402
from common.np_ml import transform  # noqa: E402
from pipelines.common.metrics import psi, psi_reference  # noqa: E402
from pipelines.common.report import PhaseReport  # noqa: E402

ART = HERE / "artifacts"


def main() -> None:
    F = store.load(HERE, "features")
    S = store.load(HERE, "split")
    fin = store.load(HERE, "final")
    rows, X, y, tr, te, Xte = F["rows"], F["X"], F["y"], S["tr"], S["te"], S["Xte"]
    name, model, thr, m_te = fin["algorithm"], fin["model"], fin["threshold"], fin["test"]
    rep = PhaseReport(HERE, 11, L.TITLE, "phase11_deployment.py")
    ART.mkdir(parents=True, exist_ok=True)

    rep.step(50)
    with open(ART / "repeat_model.pkl", "wb") as fh:
        pickle.dump({"algorithm": name, "hp": fin["hp"], "threshold": thr, "model": model}, fh)
    with open(ART / "repeat_model.pkl", "rb") as fh:
        back = pickle.load(fh)
    same = np.allclose(back["model"].predict_proba(Xte), model.predict_proba(Xte))
    rep.kv([("File", "artifacts/repeat_model.pkl"), ("Size", f"{(ART / 'repeat_model.pkl').stat().st_size / 1e3:.0f} kB"),
            ("Reloaded copy predicts identically", "yes" if same else "NO")])

    rep.step(51)
    pre = {"params": F["params"], "numeric": F["numeric"], "skewed_log1p": F["skewed"], "cutoff": F["cutoff"],
           "horizon_days": F["horizon"], "labels": L.LABELS}
    store.save_json(ART / "repeat_preprocessing.json", pre)
    rep.text("Saved with the model: the feature list, which features are log-transformed, the training medians, "
             "means and standard deviations, the country vocabulary, the cutoff and the 90-day horizon.")

    def predict_customer(c: dict) -> float:
        r = {k: c.get(k) for k in F["numeric"] + ["country"]}
        for k in pre["skewed_log1p"]:
            if r.get(k) is not None:
                r[k] = math.copysign(math.log1p(abs(r[k])), r[k])
        return float(back["model"].predict_proba(transform([r], pre["params"]))[0, 1])

    rep.step(52)
    scores_all = model.predict_proba(X)[:, 1]
    spend = np.array([math.expm1(r["monetary"]) if r["monetary"] >= 0 else -math.expm1(-r["monetary"]) for r in rows])
    at_risk = (scores_all < thr) & (spend >= np.quantile(spend, 0.75))
    keyed = lambda n: n.lower().replace(" ", "_")  # noqa: E731
    bm = lambda m: {"accuracy": round(m["accuracy"], 4), "precision": round(m["precision"], 4),  # noqa: E731
                    "recall": round(m["recall"], 4), "f1": round(m["f1"], 4),
                    "roc_auc": round(m["roc_auc"], 4) if m.get("roc_auc") is not None else None}
    summary = {
        "task": "will the customer buy again in the next 90 days",
        "dataset": "UCI Online Retail II (Chen 2019), Dec 2009 - Dec 2011",
        "pipeline": "ml/pipelines/buy_again_online_retail (phases 1-11, one file per phase)",
        "cutoff": F["cutoff"], "horizon_days": F["horizon"],
        "customers": int(len(y)), "test_customers": int(len(te)), "came_back_share": round(float(y.mean()), 4),
        "model": name, "threshold": thr, "hyperparameters": fin["hp"],
        "metrics_test": bm(m_te),
        "comparison_test": {keyed(n): bm(m) for n, m in fin["test_all"].items()},
        "features": F["numeric"] + ["country"],
        "scored": {"predicted_back": int((scores_all >= thr).sum()), "predicted_not_back": int((scores_all < thr).sum()),
                   "high_value_at_risk": int(at_risk.sum()),
                   "high_value_at_risk_spend": round(float(spend[at_risk].sum()), 2)},
        "at_risk_examples": [{"customer_id": rows[i]["customer_id"], "net_spend": round(float(spend[i]), 2),
                              "days_since_last": rows[i]["recency_days"], "p_back": round(float(scores_all[i]), 3)}
                             for i in np.argsort(-spend * at_risk)[:8] if at_risk[i]],
        "trained_at": date.today().isoformat(),
    }
    store.save_json(ART / "repeat_model.json", summary)
    rep.text("`artifacts/repeat_model.json` holds the test metrics, the comparison of all models and the scored "
             "customer base. The backend serves it at **GET /api/ai/retail-repeat-model** "
             "(`backend/app/services/retail_repeat.py`).")
    try:
        sys.path.insert(0, str(store.ROOT))
        out = importlib.import_module("backend.app.services.retail_repeat").summary()
        rep.text(f"In-process API test: the service returned model `{out.get('model')}` with test F1 "
                 f"{out.get('metrics_test', {}).get('f1')}: **{'matches' if out.get('model') == name else 'MISMATCH'}**.")
    except Exception as e:  # noqa: BLE001
        rep.text(f"In-process API test skipped ({type(e).__name__}: {e}).")

    rep.step(53)
    rep.text("Admin console → Models page, card **'Will the customer buy again?'**: test scores, number of "
             "high-value customers predicted not to return and the spend they represent.")

    rep.step(54)
    cases = [("Loyal regular", {"recency_days": 5, "frequency": 30, "monetary": 8000, "avg_basket": 260, "avg_items": 150,
                                "n_products": 200, "tenure_days": 600, "days_between": 20, "return_rate": 0.01,
                                "purchases_last_90": 5, "bought_same_season_last_year": 1, "country": "United Kingdom"}),
             ("One-time buyer long ago", {"recency_days": 300, "frequency": 1, "monetary": 150, "avg_basket": 150,
                                          "avg_items": 60, "n_products": 12, "tenure_days": 300, "days_between": None,
                                          "return_rate": 0, "purchases_last_90": 0, "bought_same_season_last_year": 0,
                                          "country": "France"}),
             ("Unknown country, many blanks", {"recency_days": 40, "frequency": 3, "country": "Atlantis"}),
             ("Big returner", {"recency_days": 20, "frequency": 6, "monetary": 100, "avg_basket": 300, "avg_items": 80,
                               "n_products": 40, "tenure_days": 400, "days_between": 70, "return_rate": 0.9,
                               "purchases_last_90": 1, "bought_same_season_last_year": 1, "country": "Germany"})]
    out_rows = []
    for lab, cc in cases:
        try:
            p = predict_customer(cc)
            out_rows.append((lab, round(p, 3), L.LABELS[int(p >= thr)], "ok"))
        except Exception as e:  # noqa: BLE001
            out_rows.append((lab, "-", "-", f"ERROR {type(e).__name__}"))
    rep.table(["Input", "P(came back)", "Prediction", "Result"], out_rows)
    rep.text("Hand-written customers go through the **saved** preprocessing and model. Missing values fall back to "
             "the training medians and an unknown country to the 'other' column, so incomplete input does not "
             "break the prediction.")

    rep.step(55)
    ref = {}
    for k in ["recency_days", "frequency", "monetary"]:
        ref[k] = psi_reference([rows[i][k] for i in tr])
    store.save_json(ART / "repeat_monitoring_reference.json",
                    {"features": ref, "test_f1": round(m_te["f1"], 4), "alert_if_f1_below": round(m_te["f1"] - 0.05, 4)})
    psi_rows = []
    for k, r in ref.items():
        psi_rows.append((k, round(psi(r["edges"], r["share"], [rows[i][k] for i in te]), 4)))
    rep.table(["Feature", "PSI test vs training"], psi_rows)
    rep.bullets([
        "Each quarter, move the cutoff forward, rebuild the customer table (Phase 4) and compare the new customers' "
        "feature distributions with `repeat_monitoring_reference.json` (PSI > 0.25 → retrain).",
        f"After 90 days the true outcome is known: alert if F1 falls below {round(m_te['f1'] - 0.05, 3)}.",
        "Retrain by rerunning phases 1 to 11; the API reads the new JSON on restart.",
    ])
    rep.save("phase11_deployment.md")


if __name__ == "__main__":
    main()
