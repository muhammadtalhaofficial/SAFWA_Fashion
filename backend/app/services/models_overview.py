"""One summary card per trained model, read from the artifacts the training scripts write.

Nothing here is typed in by hand: every number comes from a JSON file under ml/. If a
model has not been trained, its card says so instead of showing a number.
"""

from __future__ import annotations

import json
from pathlib import Path

_ML = Path(__file__).resolve().parents[3] / "ml"


def _load(rel: str) -> dict | None:
    p = _ML / rel
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _pct(v: float, d: int = 1) -> str:
    return f"{v * 100:.{d}f}%"


def _card(**kw) -> dict:
    base = {"status": "trained", "baseline": None, "baseline_score": None, "verdict": None, "notes": []}
    base.update(kw)
    return base


def _missing(id_: str, name: str, group: str, script: str) -> dict:
    return {"id": id_, "name": name, "group": group, "status": "not trained", "script": script}


def _cleaning() -> dict:
    raw = _load("data_cleaning/hm/reports/hm_01_raw_profile.json")
    clean = _load("data_cleaning/hm/reports/hm_02_clean_profile.json")
    log = _load("data_cleaning/hm/reports/hm_02_cleaning_log.json")
    if not (raw and clean and log):
        return _missing("hm-cleaning", "H&M data cleaning", "H&M pipeline", "ml/data_cleaning/hm/step2_clean.py")
    miss_before = sum(v["missing"] for t in ("customers", "articles") for v in raw[t]["missing"].values())
    rt, ct = raw["transactions"], clean["transactions"]
    rules = {s["rule"]: s for s in log["steps"]}
    return _card(
        id="hm-cleaning", group="H&M pipeline", name="H&M data cleaning",
        task="Profile the raw files, apply logged cleaning rules, write model-ready files",
        algorithm=f"{len(log['steps'])} rules (customers C1-C7, articles A1-A5, transactions T1-T6)",
        dataset="H&M Personalized Fashion Recommendations (Kaggle)",
        split="Not a model: every rule records rows before and after",
        metric="Purchase lines after cleaning",
        score=f"{ct['line_items']:,}",
        baseline="Raw transaction rows", baseline_score=f"{rt['rows']:,}",
        verdict="done",
        used_in="Every H&M model below",
        report="ml/data_cleaning/hm/reports/HM_BEFORE_AFTER.md", script="ml/data_cleaning/hm/step2_clean.py",
        trained_at=clean.get("generated"),
        notes=[f"Missing values in customers and articles: {miss_before:,} before, "
               f"{clean['customers']['missing_values'] + clean['articles']['missing_values']:,} after",
               f"{rules['T4']['rows_removed']:,} price outliers removed (log price per product type)",
               f"{rules['T5']['rows_removed']:,} repeated same-day rows merged into a quantity column"],
    )


def _demand_category() -> dict:
    d = _load("models/demand_by_category/artifacts/demand_by_category.json")
    if not d:
        return _missing("demand-category", "Demand per category", "H&M pipeline", "ml/models/demand_by_category/train.py")
    s, b = d["comparison"][d["model"]], d["comparison"][d["best_baseline"]]
    best_h1 = min(v["wape_h1"] for v in d["comparison"].values() if v["kind"] == "baseline")
    return _card(
        id="demand-category", group="H&M pipeline", name="Demand forecast per category",
        task=f"Weekly units for {d['categories']} store categories, 1 to {d['horizon_weeks']} weeks ahead",
        algorithm=d["model"],
        dataset=f"Cleaned H&M weekly sales, {d['weeks']} weeks",
        split=f"Tuned {d['tuning_weeks'][0]} to {d['tuning_weeks'][1]}; tested {d['test_weeks'][0]} to {d['test_weeks'][1]}",
        metric="WAPE next week (lower is better)", score=_pct(s["wape_h1"]),
        baseline="Best baseline", baseline_score=_pct(best_h1),
        verdict="better" if s["wape_h1"] < best_h1 else "worse",
        used_in="Admin · Forecast (category forecast, stock planner)", report="ml/models/demand_by_category/reports/DEMAND_BY_CATEGORY.md",
        script="ml/models/demand_by_category/train.py", trained_at=d.get("trained_at"),
        notes=[f"1 to 4 weeks ahead: {_pct(s['wape_h1_4'])} vs {_pct(b['wape_h1_4'])} for {d['best_baseline'].strip()}"
               + (" (baseline better there)" if b["wape_h1_4"] < s["wape_h1_4"] else "")],
    )


def _demand_total() -> dict:
    d = _load("models/store_demand_forecast/artifacts/demand_lr.json")
    if not d:
        return _missing("demand-total", "Demand, store total", "H&M pipeline", "ml/models/store_demand_forecast/train.py")
    m = d["metrics"]
    return _card(
        id="demand-total", group="H&M pipeline", name="Demand forecast, store total",
        task="Weekly units for the whole store", algorithm="Linear Regression (trend + yearly seasonality, log units)",
        dataset=f"H&M weekly sales, {d['weeks']} weeks",
        split=f"Chronological: first {d['split']['train']} weeks train, last {d['split']['test']} test",
        metric="R² on test weeks", score=f"{m['r2']:.3f}",
        verdict="no baseline",
        used_in="Admin · Overview and Forecast charts", report="ml/README.md",
        script="ml/models/store_demand_forecast/train.py", trained_at=d.get("trained_at"),
        notes=[f"Mean absolute error {m['mae_pct']}% of weekly units",
               "Older model with no baseline comparison; the per-category model above is the one compared with baselines"],
    )


def _segments() -> dict:
    d = _load("models/customer_rfm_segments/artifacts/customer_segments.json")
    if not d:
        return _missing("segments", "Customer segments", "H&M pipeline", "ml/models/customer_rfm_segments/train.py")
    v = d["validation"]
    sel = next(r for r in d["k_selection"] if r["k"] == d["k"])
    return _card(
        id="segments", group="H&M pipeline", name="Customer segments",
        task="Group customers by recency, frequency and spend", algorithm=f"K-Means, k = {d['k']}",
        dataset=f"{d['customers']:,} H&M customers, purchases before {d['cutoff']}",
        split=f"Checked on held-out weeks {d['held_out_weeks'][0]} to {d['held_out_weeks'][1]}",
        metric="Variance of 'bought again' explained", score=_pct(v["eta_squared_kmeans"]),
        baseline="Rule-based RFM scores", baseline_score=_pct(v["eta_squared_rfm_scores"]),
        verdict="better" if v["eta_squared_kmeans"] > v["eta_squared_rfm_scores"] else "worse",
        used_in="Admin · ML Analytics", report="ml/models/customer_rfm_segments/reports/CUSTOMER_SEGMENTS.md",
        script="ml/models/customer_rfm_segments/train.py", trained_at=d.get("trained_at"),
        notes=[f"k chosen by silhouette ({sel['silhouette']:.3f}) and stability across seeds ({sel['stability_ari']:.3f})"],
    )


def _recommendations() -> dict:
    d = _load("models/product_recommendations/artifacts/recommendations.json")
    if not d:
        return _missing("recs", "Recommendations", "H&M pipeline", "ml/models/product_recommendations/train.py")
    s, b = d["results"][d["served"]], d["results"][d["best_baseline"]]
    return _card(
        id="recs", group="H&M pipeline", name="Product recommendations",
        task="12 articles per customer for the coming week", algorithm=d["served"] + " over candidates",
        dataset=f"Cleaned H&M purchases, {d['weeks']['history_days'] // 7} weeks of history",
        split=f"Trained {d['weeks']['tuning'][0]} week; tested {d['weeks']['test'][0]} to {d['weeks']['test'][1]}",
        metric="MAP@12", score=f"{s['map12']:.4f}",
        baseline=d["best_baseline"], baseline_score=f"{b['map12']:.4f}",
        verdict="better" if s["map12"] > b["map12"] else "worse",
        used_in="Admin · ML Analytics", report="ml/models/product_recommendations/reports/RECOMMENDATIONS.md",
        script="ml/models/product_recommendations/train.py", trained_at=d.get("trained_at"),
        notes=[f"Hit rate {_pct(s['hit_rate'])}: customers with at least one right article in 12"],
    )


def _fit() -> dict:
    d = _load("pipelines/size_fit_renttherunway/artifacts/comparison.json")
    if not d:
        return _missing("fit", "Size fit", "Store", "ml/pipelines/size_fit_renttherunway/phase11_deployment.py")
    active = d["active_model"]
    s, b = d[active], d["baseline"]
    names = {"linear_regression": "Linear Regression", "logistic_regression": "Logistic Regression",
             "gradient_descent": "Gradient Descent", "svm": "Linear SVM", "knn": "k-Nearest Neighbours",
             "decision_tree": "Decision Tree", "random_forest": "Random Forest", "gradient_boosting": "Gradient Boosting"}
    notes = [f"{names.get(active, active)} is served: chosen on validation macro F1 after tuning (Phase 9); "
             "test scored once (Phase 10)"]
    if s.get("roc_auc") is not None:
        notes.append(f"ROC-AUC (one vs rest) {s['roc_auc']:.3f}")
    return _card(
        id="fit", group="Store", name="Size fit (small, fit, large)",
        task="Predict whether a size will fit from body measurements", algorithm=names.get(active, active),
        dataset=d["dataset"], split=f"Stratified 70/15/15 split; {d['test_rows']:,} test rentals",
        metric="Macro F1 (classes are imbalanced)", score=f"{s['macro_f1']:.3f}",
        baseline="Always 'fit'", baseline_score=f"{b['macro_f1']:.3f}",
        verdict="better" if s["macro_f1"] > b["macro_f1"] else "worse",
        used_in="Store · Size Finder",
        report="ml/pipelines/size_fit_renttherunway/reports/",
        script="ml/pipelines/size_fit_renttherunway/phase01-11",
        trained_at=d.get("trained_at"), notes=notes,
    )


def _retail_repeat() -> dict:
    d = _load("pipelines/buy_again_online_retail/artifacts/repeat_model.json")
    if not d:
        return _missing("retail-repeat", "Repeat purchase", "Online Retail II",
                        "ml/pipelines/buy_again_online_retail/phase11_deployment.py")
    m, b = d["metrics_test"], d["comparison_test"]["baseline"]
    sc = d["scored"]
    return _card(
        id="retail-repeat", group="Online Retail II", name="Will the customer buy again?",
        task=f"Buys again in the {d['horizon_days']} days after {d['cutoff']}", algorithm=d["model"],
        dataset=f"{d['customers']:,} customers, UCI Online Retail II",
        split=f"Stratified 70/15/15 by customer; {d['test_customers']:,} test customers",
        metric="F1 (came back)", score=f"{m['f1']:.3f}",
        baseline="Rule: bought in the last 90 days", baseline_score=f"{b['f1']:.3f}",
        verdict="better" if m["f1"] > b["f1"] else "worse",
        used_in="Admin · Models", report="ml/pipelines/buy_again_online_retail/reports/",
        script="ml/pipelines/buy_again_online_retail/phase01-11", trained_at=d.get("trained_at"),
        notes=[f"ROC-AUC {m['roc_auc']:.3f} vs {b['roc_auc']:.3f} for the rule",
               f"{sc['high_value_at_risk']:,} high-value customers predicted not to return "
               f"(£{sc['high_value_at_risk_spend']:,.0f} past spend)"],
    )


def _sentiment() -> dict:
    d = _load("models/review_sentiment/artifacts/sentiment_nb.json")
    if not d:
        return _missing("sentiment", "Review sentiment", "Store", "ml/models/review_sentiment/train.py")
    dist = d["sentiment_distribution"]
    p = max(dist.values()) / 100
    majority_f1 = (2 * p / (1 + p)) / 3  # macro F1 of always predicting the majority class
    return _card(
        id="sentiment", group="Store", name="Review sentiment",
        task="Negative, neutral or positive review", algorithm="Multinomial Naive Bayes (words, phrases, negation)",
        dataset=f"{d['reviews']:,} {d['dataset']}", split="Held-out test split",
        metric="Macro F1", score=f"{d['metrics']['macro_f1']:.3f}",
        baseline="Always 'positive'", baseline_score=f"{majority_f1:.3f}",
        verdict="better" if d["metrics"]["macro_f1"] > majority_f1 else "worse",
        used_in="Admin · ML Analytics, store reviews", report="ml/README.md", script="ml/models/review_sentiment/train.py",
        trained_at=d.get("trained_at"),
        notes=[f"Accuracy {_pct(d['metrics']['accuracy'])} is below the {_pct(p)} of always saying 'positive'; "
               "macro F1 is the fair measure here"]
        + ([f"One-line review titles: macro F1 {d['metrics']['macro_f1_titles']:.3f}"] if "macro_f1_titles" in d["metrics"] else [])
        + ([f"Previous single-word version: {prev['test_macro_f1_reviews']:.3f}"]
           if (prev := (d.get("comparison") or {}).get("Naive Bayes · single words (previous)")) else []),
    )


def _hm_churn_pipeline() -> dict:
    d = _load("pipelines/churn_hm/artifacts/churn_model.json")
    if not d:
        return _missing("hm-churn-pipeline", "Churn prediction", "H&M pipeline",
                        "ml/pipelines/churn_hm/phase01-11")
    m, b, o = d["metrics_test"], d["metrics_baseline"], d["metrics_later_month"]
    today = d.get("today", {})
    return _card(
        id="hm-churn-pipeline", group="H&M pipeline", name="Churn prediction (11-phase pipeline)",
        task=f"Buys again in the {d['horizon_days']} days after {d['cutoff']}", algorithm=d["model"],
        dataset=f"{d['customers_sample']:,}-customer stratified sample of {d['customers_full']:,} H&M customers",
        split=f"Stratified 70/15/15 by customer; {d['test_customers']:,} test customers + a later month",
        metric="F1 (bought again)", score=f"{m['f1']:.3f}",
        baseline=d["best_baseline"].replace(" (baseline)", ""), baseline_score=f"{b['f1']:.3f}",
        verdict="better" if m["f1"] > b["f1"] else "worse",
        used_in="Admin · ML Analytics (churn panel); POST /api/ai/hm-churn-predict",
        report="ml/pipelines/churn_hm/reports/",
        script="ml/pipelines/churn_hm/phase01-11", trained_at=d.get("trained_at"),
        notes=[f"ROC-AUC {m['roc_auc']:.3f} vs {b['roc_auc']:.3f} for the baseline",
               f"Later month (cutoff {o['cutoff']}, {o['customers']:,} customers): F1 {o['f1']:.3f}, "
               f"ROC-AUC {o['roc_auc']:.3f}"]
              + ([f"Scores all {today['customers']:,} customers as of {today['cutoff']} for the contact list"]
                 if today else []),
    )


def overview() -> dict:
    cards = [_cleaning(), _demand_category(), _segments(), _recommendations(), _hm_churn_pipeline(), _demand_total(),
             _fit(), _sentiment(), _retail_repeat()]
    trained = [c for c in cards if c.get("status") == "trained" and c.get("verdict") in ("better", "worse")]
    return {
        "cards": cards,
        "summary": {
            "models": len([c for c in cards if c["id"] != "hm-cleaning"]),
            "compared_with_baseline": len(trained),
            "beat_baseline": len([c for c in trained if c["verdict"] == "better"]),
        },
        "note": "Every number is read from the artifacts in ml/ written by the training scripts.",
    }
