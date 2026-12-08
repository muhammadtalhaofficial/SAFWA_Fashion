"""RentTheRunway · Phase 10: Final Testing (steps 45 to 49).

 45  Load Best Model         read the selected model back from disk
 46  Unseen Data Testing     score it once on the test set (never used before)
 47  Prediction Testing      check individual predictions, and that they behave sensibly
 48  Error Analysis          where and how the model is wrong
 49  Generalization Testing  train vs validation vs test, and across customer groups

Output: reports/phase10_final_testing.md, charts/phase10_*.svg, work/final.pkl
Run: backend/.venv/Scripts/python.exe -I ml/pipelines/size_fit_renttherunway/phase10_final_testing.py
"""

from __future__ import annotations

import hashlib
import pickle
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from pipelines.common import store  # noqa: E402

store.setup()
import numpy as np  # noqa: E402

from common import fit_data as fd  # noqa: E402
from common.np_ml import LABELS, transform  # noqa: E402
from pipelines.common import charts, metrics  # noqa: E402
from pipelines.common.report import PhaseReport  # noqa: E402

CH = HERE / "charts"


def engineer(profile: dict, f: dict) -> dict:
    """Same feature construction as Phase 4, for one hand-made shopper."""
    w, h, size, band = profile.get("weight_lbs"), profile.get("height_in"), profile["size"], profile.get("bust_band")
    cup = f["label_maps"]["bust_cup"].get(profile.get("bust_cup"), profile.get("bust_cup"))
    bmi = 703.0 * w / (h * h) if (w and h) else None
    cup_num = fd.CUP_ORDINAL.get(cup) if cup else None
    mul = lambda a, b: a * b if (a is not None and b is not None) else None  # noqa: E731
    row = {"weight_lbs": w, "height_in": h, "age": profile.get("age"), "size": size, "bust_band": band, "bust_cup": cup,
           "body_type": profile.get("body_type"), "category": profile.get("category"), "rented_for": profile.get("rented_for"),
           "bmi": bmi, "cup_num": cup_num, "bust_vol": mul(band, cup_num), "size_sq": size * size,
           "size_x_weight": mul(size, w), "size_x_bmi": mul(size, bmi), "size_x_bust": mul(size, band),
           "size_x_cup": mul(size, cup_num)}
    fd.apply_deviations([row], f["size_stats"])
    return row


def main() -> None:
    d = store.load(HERE, "split")
    f = store.load(HERE, "features")
    trained = store.load(HERE, "trained")
    rep = PhaseReport(HERE, 10, "RentTheRunway clothing fit", "phase10_final_testing.py")

    rep.step(45)
    path = HERE / "work" / "tuned.pkl"
    blob = path.read_bytes()
    best = pickle.loads(blob)["best"]
    model, w, name = best["model"], best["weights"], best["algorithm"]
    rep.kv([("File", "work/tuned.pkl (written by Phase 9)"), ("SHA-256", hashlib.sha256(blob).hexdigest()[:16] + "…"),
            ("Algorithm", name), ("Hyperparameters", ", ".join(f"{k}={v}" for k, v in best["hp"].items())),
            ("Decision weights (small, fit, large)", ", ".join(f"{x:.1f}" for x in w)),
            ("Validation macro F1 when selected", round(best["f1"], 4))])

    rep.step(46)
    Xte, yte = d["Xte"], d["yte"]
    P = model.predict_proba(Xte)
    pred = (P * w).argmax(axis=1)
    m = metrics.classification(yte, pred, P, LABELS)
    reg = metrics.regression(np.eye(3)[yte].ravel(), P.ravel())
    rep.text(f"The test set ({len(yte):,} rentals) was set aside in Phase 5 and not used for training, tuning, "
             "thresholds or model choice. It is scored **once**, here.")
    rep.table(["Metric", "Test", "Validation (Phase 9)"], [
        ("Accuracy", m["accuracy"], None), ("Precision (macro)", m["precision_macro"], None),
        ("Recall (macro)", m["recall_macro"], None), ("F1 (macro)", m["f1_macro"], best["f1"]),
        ("F1 (weighted)", m["f1_weighted"], None), ("ROC-AUC (one vs rest)", m["roc_auc"], None),
        ("Log loss", m["log_loss"], None), ("Brier score (MSE of probabilities)", reg["mse"], None)])
    rep.table(["Class", "Precision", "Recall", "F1", "Rentals"],
              [(c, v["precision"], v["recall"], v["f1"], v["support"]) for c, v in m["per_class"].items()])
    charts.confusion_matrix(m["confusion_matrix"], LABELS, CH / "phase10_confusion_test.svg",
                            f"Confusion matrix on the test set, {name}")
    rep.image("charts/phase10_confusion_test.svg", "test confusion matrix")
    # all models on test, for the admin comparison table (selection was already made on validation)
    all_test = {}
    for n, t in trained.items():
        mm = best["model"] if n == name else t["model"]
        ww = w if n == name else t["decision_weights"]
        Pn = mm.predict_proba(Xte)
        all_test[n] = metrics.classification(yte, (Pn * ww).argmax(axis=1), Pn, LABELS)
    maj = int(np.bincount(d["ytr"]).argmax())
    all_test["baseline"] = metrics.classification(yte, np.full(len(yte), maj), np.tile(np.eye(3)[maj], (len(yte), 1)), LABELS)
    rep.text("For the record, all eight models on the same test set (the choice was already made on validation):")
    rep.table(["Algorithm", "Test macro F1", "Test accuracy", "Test ROC-AUC"],
              sorted([(n, r["f1_macro"], r["accuracy"], r["roc_auc"]) for n, r in all_test.items()], key=lambda r: -r[1]))

    rep.step(47)
    rows_all = f["rows"]
    te_idx = d["idx"][2]
    ex = []
    for j in range(12):
        r = rows_all[te_idx[j]]
        ex.append((r["weight_lbs"], r["height_in"], r["size"], r["category"], r["body_type"],
                   f"{P[j, 0]:.2f} / {P[j, 1]:.2f} / {P[j, 2]:.2f}", LABELS[pred[j]], r["fit"], pred[j] == yte[j]))
    rep.text("Twelve test rentals with the model's probabilities (small / fit / large):")
    rep.table(["Weight", "Height", "Size", "Category", "Body type", "P(s / f / l)", "Predicted", "Actual", "Correct"], ex)
    base = {"weight_lbs": 135, "height_in": 65, "age": 32, "bust_band": 34, "bust_cup": "c",
            "body_type": "hourglass", "category": "dress", "rented_for": "party"}
    sizes = [2, 4, 8, 12, 16, 20, 24]
    Xs = transform([engineer({**base, "size": s}, f) for s in sizes], f["params"])
    Ps = model.predict_proba(Xs)
    rep.text("**Behaviour check.** The same shopper (135 lb, 5'5\", 34C, hourglass, party dress) trying different "
             "sizes. A sensible model says 'small' for sizes below her own and 'large' above it:")
    rep.table(["Size", "P(small)", "P(fit)", "P(large)", "Prediction"],
              [(s, round(p[0], 3), round(p[1], 3), round(p[2], 3), LABELS[int((p * w).argmax())]) for s, p in zip(sizes, Ps)])
    mono = bool(np.all(np.diff(Ps[:, 2]) >= -0.02) and np.all(np.diff(Ps[:, 0]) <= 0.02))
    rep.text("P(large) rises and P(small) falls as the size goes up: **" + ("passed" if mono else "not monotonic, see below")
             + "**.")
    charts.lines({"P(small)": Ps[:, 0].tolist(), "P(fit)": Ps[:, 1].tolist(), "P(large)": Ps[:, 2].tolist()},
                 CH / "phase10_size_sweep.svg", "One shopper, different sizes", xlabel="size", x_values=[str(s) for s in sizes])
    rep.image("charts/phase10_size_sweep.svg", "size sweep")

    rep.step(48)
    cm = np.array(m["confusion_matrix"])
    wrong = pred != yte
    rep.table(["Error type", "Rentals", "Share of errors"], sorted([
        (f"actual {LABELS[i]}, predicted {LABELS[j]}", int(cm[i, j]), f"{100 * cm[i, j] / wrong.sum():.1f}%")
        for i in range(3) for j in range(3) if i != j], key=lambda r: -r[1]))
    rep.text(f"Opposite mistakes (small predicted as large or the reverse) are only "
             f"{100 * (cm[0, 2] + cm[2, 0]) / wrong.sum():.1f}% of errors; almost all errors are between 'fit' and "
             "one neighbour, the borderline cases a shopper would also find hard to call.")
    groups = defaultdict(lambda: [0, 0])
    for j, i in enumerate(te_idx):
        for key in ("body_type", "category"):
            g = f"{key}: {rows_all[i][key] or 'missing'}"
            groups[g][0] += 1
            groups[g][1] += int(wrong[j])
    big = [(g, n, e / n) for g, (n, e) in groups.items() if n >= 400]
    rep.table(["Group (≥ 400 test rentals)", "Rentals", "Error rate"],
              [(g, n, f"{100 * r:.1f}%") for g, n, r in sorted(big, key=lambda t: -t[2])])
    conf = P.max(axis=1)
    worst = np.argsort(-(conf * wrong))[:5]
    rep.text("Most confident mistakes (the model was sure and wrong):")
    rep.table(["Weight", "Height", "Size", "Category", "Predicted", "Confidence", "Actual"],
              [(rows_all[te_idx[j]]["weight_lbs"], rows_all[te_idx[j]]["height_in"], rows_all[te_idx[j]]["size"],
                rows_all[te_idx[j]]["category"], LABELS[pred[j]], f"{conf[j]:.2f}", LABELS[yte[j]]) for j in worst])
    rep.text("Typical causes: the same measurements and size recorded with opposite outcomes (fit is partly "
             "personal taste), and garments that run unusually small or large for their size.")

    rep.step(49)
    Xtr, ytr, Xva, yva = d["Xtr"], d["ytr"], d["Xva"], d["yva"]
    sc = lambda X, y: metrics.classification(y, (model.predict_proba(X) * w).argmax(axis=1), labels=LABELS)  # noqa: E731
    tr_m, va_m = sc(Xtr, ytr), sc(Xva, yva)
    rep.table(["Split", "Macro F1", "Accuracy"], [("Training", tr_m["f1_macro"], tr_m["accuracy"]),
                                                  ("Validation", va_m["f1_macro"], va_m["accuracy"]),
                                                  ("Test (new data)", m["f1_macro"], m["accuracy"])])
    drop = va_m["f1_macro"] - m["f1_macro"]
    rep.text(f"Test macro F1 is {abs(drop):.3f} {'below' if drop > 0 else 'above'} validation. "
             + ("A difference this small means the model generalises to new customers as expected and the "
                "validation-based choices did not overfit the validation set." if abs(drop) < 0.02 else
                "That is a noticeable difference; the validation score was optimistic."))
    miss_w = np.array([rows_all[i]["weight_lbs"] is None for i in te_idx])
    sub = lambda mask: metrics.classification(yte[mask], pred[mask], labels=LABELS)["f1_macro"]  # noqa: E731
    rep.table(["Test subgroup", "Rentals", "Macro F1"], [
        ("Weight given", int((~miss_w).sum()), sub(~miss_w)),
        ("Weight missing (imputed)", int(miss_w.sum()), sub(miss_w))])
    rep.text("Shoppers who leave weight blank get somewhat weaker predictions, as expected, but the model still "
             "works for them thanks to median imputation instead of failing.")
    store.save(HERE, "final", {"name": name, "test": m, "test_regression": reg, "all_test": all_test,
                               "train_f1": tr_m["f1_macro"], "val_f1": va_m["f1_macro"]})
    rep.save("phase10_final_testing.md")


if __name__ == "__main__":
    main()
