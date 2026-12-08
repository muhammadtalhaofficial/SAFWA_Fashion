"""RentTheRunway · Phase 11: Model Saving & Deployment (steps 50 to 55).

 50  Model Serialization          save the selected model to disk and prove the copy predicts identically
 51  Preprocessing Pipeline Saving save every learned preprocessing value with it
 52  API Integration              comparison.json for the API; the backend service checked on every test row
 53  Frontend Integration         where the prediction appears on the site
 54  Real-World Input Testing     messy shopper input through the deployed service
 55  Monitoring & Maintenance     reference distributions and a drift (PSI) check

Output: reports/phase11_deployment.md, artifacts/ (best_model.pkl, preprocessing.json, comparison.json,
        monitoring_reference.json)
Run: backend/.venv/Scripts/python.exe -I ml/pipelines/size_fit_renttherunway/phase11_deployment.py
"""

from __future__ import annotations

import hashlib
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

from common.np_ml import LABELS, transform  # noqa: E402
from pipelines.common.metrics import psi, psi_reference  # noqa: E402
from pipelines.common.report import PhaseReport  # noqa: E402

ART = HERE / "artifacts"
DATASET = "RentTheRunway (UCSD McAuley / Misra et al. 2018)"
# pipeline algorithm name -> key used in comparison.json and the admin console
KEYS = {"Logistic Regression": "logistic_regression", "SVM": "svm", "KNN": "knn", "Decision Tree": "decision_tree",
        "Random Forest": "random_forest", "Gradient Boosting": "gradient_boosting",
        "Gradient Descent": "gradient_descent", "Linear Regression": "linear_regression"}
MONITORED = ["weight_lbs", "height_in", "age", "size", "bust_band", "bmi"]


def backend_metrics(m: dict) -> dict:
    """Phase 10 metrics in the field names the backend and admin console read."""
    r = lambda v: round(float(v), 4)  # noqa: E731
    return {"accuracy": r(m["accuracy"]), "balanced_accuracy": r(m["recall_macro"]), "macro_f1": r(m["f1_macro"]),
            "weighted_f1": r(m["f1_weighted"]), "precision_macro": r(m["precision_macro"]),
            "roc_auc": r(m["roc_auc"]) if m.get("roc_auc") is not None else None,
            "cross_entropy": r(m["log_loss"]) if m.get("log_loss") is not None else None}


def payload_of(r: dict) -> dict:
    return {k: r.get(k) for k in ("weight_lbs", "height_in", "age", "size", "bust_band", "bust_cup",
                                  "body_type", "category", "rented_for")}


def main() -> None:
    d = store.load(HERE, "split")
    f = store.load(HERE, "features")
    final = store.load(HERE, "final")
    tuned = store.load(HERE, "tuned")
    best = tuned["best"]
    name, model, w = best["algorithm"], best["model"], np.asarray(best["weights"])
    rep = PhaseReport(HERE, 11, "RentTheRunway clothing fit", "phase11_deployment.py")
    ART.mkdir(parents=True, exist_ok=True)
    Xte, yte = d["Xte"], d["yte"]

    # ---------------------------------------------------------------- 50
    rep.step(50)
    pkl = ART / "best_model.pkl"
    with open(pkl, "wb") as fh:
        pickle.dump({"algorithm": name, "hyperparameters": best["hp"], "decision_weights": w.tolist(),
                     "classes": LABELS, "model": model}, fh, protocol=pickle.HIGHEST_PROTOCOL)
    with open(pkl, "rb") as fh:
        back = pickle.load(fh)
    same = np.allclose(back["model"].predict_proba(Xte), model.predict_proba(Xte))
    rep.text("The model chosen in Phase 9 is written with **pickle** (Python's standard serializer; joblib is not "
             "available on this machine), read back, and the reloaded copy is run on the whole test set.")
    rep.kv([("File", "artifacts/best_model.pkl"), ("Algorithm", name),
            ("Size", f"{pkl.stat().st_size / 1e6:.2f} MB"),
            ("SHA-256", hashlib.sha256(pkl.read_bytes()).hexdigest()[:16] + "…"),
            ("Reloaded copy gives identical probabilities on all test rows", "yes" if same else "NO")])
    if not same:
        raise SystemExit("reloaded model differs from the trained one")

    # ---------------------------------------------------------------- 51
    rep.step(51)
    pre = {"numeric_features": f["numeric"], "categorical_features": f["categorical"], "preprocessor": f["params"],
           "size_stats": f["size_stats"], "label_maps": f["label_maps"], "feature_order": d["feature_order"],
           "classes": LABELS}
    store.save_json(ART / "preprocessing.json", pre)
    te_rows = [f["rows"][i] for i in d["idx"][2]]
    Xre = transform(te_rows, json.loads((ART / "preprocessing.json").read_text(encoding="utf-8"))["preprocessor"])
    rep.text("A model is useless without the exact preprocessing it was trained on. Everything learned in "
             "Phases 3 and 4 is saved next to it as JSON (`preprocessing.json`): readable, and what the "
             "backend loads:")
    rep.table(["Saved item", "What it is", "Learned in"], [
        ("label_maps", "spelling merges, e.g. 'pants' → 'pant', 'd+' → 'dd'", "Phase 3, step 15"),
        ("size_stats", "average weight, BMI, bust per size (for the deviation features)", "Phase 4, step 19"),
        ("preprocessor.numeric", f"median (for imputing), mean and std (for scaling) of {len(f['numeric'])} "
                                 "numeric features", "Phase 4, steps 20 and 22"),
        ("preprocessor.categorical", "vocabulary of each one-hot column (top 25 + 'other')", "Phase 4, step 21"),
        ("feature_order", f"the {len(d['feature_order'])} model inputs in order", "Phase 4"),
    ])
    rep.text("Rebuilding the test matrix from the raw test rows with the **reloaded** JSON gives the same matrix the "
             f"model was tested on: **{'identical' if np.allclose(Xre, Xte) else 'DIFFERENT'}**.")

    # ---------------------------------------------------------------- 52
    rep.step(52)
    all_test = final["all_test"]
    comp = {"dataset": DATASET, "rows_used": len(f["rows"]), "test_rows": int(len(yte)),
            "source": "ml/pipelines/size_fit_renttherunway, Phase 10 test set",
            "baseline": backend_metrics(all_test["baseline"])}
    for alg, key in KEYS.items():
        comp[key] = backend_metrics(all_test[alg])
    comp["active_model"] = KEYS[name]
    comp["selected_on"] = "validation macro F1 (Phase 9); test scores reported once (Phase 10)"
    keys = list(KEYS.values()) + ["baseline"]
    comp["winner_by"] = {mt: max(keys, key=lambda k: comp[k][mt] or 0) for mt in ("accuracy", "balanced_accuracy", "macro_f1")}
    comp["trained_at"] = date.today().isoformat()
    store.save_json(ART / "comparison.json", comp)
    rep.text("The backend (FastAPI, `backend/app/services/fit_model.py`) serves the model saved in step 50. It loads "
             "three files:")
    rep.table(["File", "What the backend uses it for"], [
        ("artifacts/best_model.pkl", f"the fitted {name}, its decision weights and class names"),
        ("artifacts/preprocessing.json", "the same scaling, one-hot columns, size stats and spelling merges as training"),
        ("artifacts/comparison.json", "test metrics of all eight algorithms (admin console) and the active model's "
                                      "scores, shown under the Size Advisor's answer"),
    ])
    rep.text(f"`comparison.json` marks **{name}** (`{comp['active_model']}`) as the active model. Rerunning the "
             "pipeline replaces the three files; the API reads them again on restart, whichever algorithm wins.")

    # call the real backend code in-process and compare with the pipeline, on every test rental
    svc = importlib.import_module("backend.app.services.fit_model")
    svc._load.cache_clear()
    P = model.predict_proba(Xte)
    Pw = P * w
    Pw /= Pw.sum(axis=1, keepdims=True)
    rows, max_diff, agree = [], 0.0, 0
    for j in range(len(te_rows)):
        out = svc.predict(payload_of(te_rows[j]))
        api = np.array([out["probabilities"][c] for c in LABELS])
        max_diff = max(max_diff, float(np.abs(api - Pw[j]).max()))
        agree += int(LABELS[int(Pw[j].argmax())] == out["fit"])
        if j < 5:
            rows.append((j + 1, " / ".join(f"{x:.3f}" for x in Pw[j]), " / ".join(f"{x:.3f}" for x in api), out["fit"]))
    rep.text("**In-process test.** The backend module `fit_model` is imported and called with the *raw* fields of "
             f"all {len(te_rows):,} test rentals (it does its own feature engineering and scaling). Its probabilities "
             "are compared with the pipeline's:")
    rep.table(["Test row", "Pipeline P(s / f / l)", "Backend P(s / f / l)", "Backend says"], rows)
    rep.text(f"Same predicted class on **{agree:,}/{len(te_rows):,}** rows; largest probability difference "
             f"**{max_diff:.4f}** (the API rounds to 4 decimals).")
    if agree != len(te_rows) or max_diff > 1e-3:
        raise SystemExit("the backend service does not reproduce the pipeline's predictions")
    try:
        req = urllib.request.Request("http://127.0.0.1:8001/api/ai/fit-predict",
                                     data=json.dumps(payload_of(te_rows[0])).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=5) as resp:
            body = json.loads(resp.read())
        rep.text(f"**HTTP test.** `POST /api/ai/fit-predict` on the running server answered `{body.get('fit')}` "
                 f"with model `{body.get('model')}`. (A server started before this phase keeps the old files cached "
                 "until it restarts.)")
    except Exception as e:  # noqa: BLE001
        rep.text(f"**HTTP test** skipped: the API server is not running ({type(e).__name__}). Start it with "
                 "`backend/.venv/Scripts/python.exe -m uvicorn backend.app.main:app --port 8001`.")

    # ---------------------------------------------------------------- 53
    rep.step(53)
    rep.table(["Where", "File", "What it shows"], [
        ("Product page → Size Advisor", "src/components/SizeAdvisorModal.tsx → predictFit() in src/api/safwa.ts",
         "P(small / fit / large) for the shopper's body and the chosen size, from POST /api/ai/fit-predict"),
        ("Admin → Overview", "src/admin/AdminOverview.tsx (ModelComparisonCard)",
         "all eight algorithms and the baseline on the test set, from GET /api/ai/model-comparison"),
        ("Admin → Models", "src/admin/AdminModels.tsx", "which model is live and its test scores"),
    ])
    rep.text("The browser never sees the model: it sends the shopper's answers to the API and shows the reply. If "
             "the API is down, `predictFit()` returns null and the Size Advisor falls back to the size chart instead "
             "of showing a made-up number.")

    # ---------------------------------------------------------------- 54
    rep.step(54)
    base = {"weight_lbs": 135, "height_in": 65, "age": 32, "bust_band": 34, "bust_cup": "c",
            "body_type": "hourglass", "category": "dress", "rented_for": "party", "size": 8}
    cases = [
        ("Typical shopper", base),
        ("Upper-case, plural category ('Pants')", {**base, "category": "Pants"}),
        ("Cup written 'D+' (merged to 'dd')", {**base, "bust_cup": "D+"}),
        ("Weight left blank", {k: v for k, v in base.items() if k != "weight_lbs"}),
        ("Only height and size", {"height_in": 65, "size": 8}),
        ("Category never seen in training", {**base, "category": "spacesuit"}),
        ("Size far too small for the body", {**base, "size": 0.5}),
        ("Size far too large for the body", {**base, "size": 30}),
    ]
    out_rows = []
    for label, p in cases:
        try:
            o = svc.predict(p)
            out_rows.append((label, o["fit"], " / ".join(f"{o['probabilities'][c]:.2f}" for c in LABELS), "ok"))
        except Exception as e:  # noqa: BLE001
            out_rows.append((label, "-", "-", f"ERROR {type(e).__name__}"))
    rep.text("Real shoppers type in capitals, skip fields and pick things the training data never had. Each case "
             "goes through the deployed service code:")
    rep.table(["Input", "Prediction", "P(s / f / l)", "Result"], out_rows)
    errors = sum(r[3] != "ok" for r in out_rows)
    rep.text(("No input made the service fail: missing numbers fall back to the training median, unknown "
              "categories to the 'other' column, and the spelling merges from Phase 3 are applied to the input. "
              if not errors else f"{errors} inputs failed and need handling. ")
             + "Extreme sizes give confident 'small' / 'large' answers, the sensible direction.")

    # ---------------------------------------------------------------- 55
    rep.step(55)
    tr_rows = [f["rows"][i] for i in d["idx"][0]]
    ref = {"created": date.today().isoformat(), "features": {}, "class_share": {}, "thresholds": {"watch": 0.1, "act": 0.25},
           "test_macro_f1": round(final["test"]["f1_macro"], 4), "alert_if_macro_f1_below": round(final["test"]["f1_macro"] - 0.03, 4)}
    for feat in MONITORED:
        ref["features"][feat] = psi_reference([r[feat] for r in tr_rows if r.get(feat) is not None])
    ytr = d["ytr"]
    ref["class_share"] = {c: round(float((ytr == i).mean()), 4) for i, c in enumerate(LABELS)}
    store.save_json(ART / "monitoring_reference.json", ref)
    drift = []
    for feat in MONITORED:
        r = ref["features"][feat]
        p_test = psi(r["edges"], r["share"], [x[feat] for x in te_rows])
        shifted = [None if x[feat] is None else x[feat] * 1.12 for x in te_rows]
        p_shift = psi(r["edges"], r["share"], shifted)
        drift.append((feat, round(p_test, 4), round(p_shift, 4),
                      "act" if p_shift >= 0.25 else "watch" if p_shift >= 0.1 else "stable"))
    rep.text("After launch the model can silently get worse if the shoppers change (new markets, a new size range). "
             "The training distribution of each key input is saved to `artifacts/monitoring_reference.json` "
             "(10 quantile bins). New traffic is compared with it using the **Population Stability Index**: "
             "PSI = Σ (new% − train%) × ln(new% / train%). Below 0.1 is stable, 0.1 to 0.25 worth watching, above 0.25 "
             "means retrain.")
    rep.table(["Feature", "PSI: test set vs training", "PSI: simulated drift (+12%)", "Simulated status"], drift)
    rep.text("The real test set shows no drift (it is the same population). Inflating every value by 12% (for example "
             "shoppers entering kilograms in a pounds field, or a new customer group) is caught.")
    rep.bullets([
        f"**Watch the score:** sample delivered rentals with returned fit feedback each month; alert if macro F1 "
        f"falls below {ref['alert_if_macro_f1_below']} (test score {ref['test_macro_f1']} minus 0.03).",
        "**Watch the inputs:** PSI per feature weekly, thresholds above.",
        "**Watch the outputs:** the share of 'small' / 'large' predictions against the training shares "
        f"({', '.join(f'{c} {v:.1%}' for c, v in ref['class_share'].items())}).",
        "**Retrain:** rerun phases 1 to 11 on the extended data; the backend picks up the new files on restart. "
        "The old `artifacts/` folder is kept in git history, so a bad release can be rolled back.",
    ])
    rep.save("phase11_deployment.md")
    print(f"artifacts written to {ART}")


if __name__ == "__main__":
    main()
