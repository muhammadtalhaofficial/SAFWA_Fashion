"""RentTheRunway · Phase 4: Data Preprocessing (steps 19 to 24).

 19  Categorical Encoding      cup size as an ordinal number; text categories one-hot
 20  Feature Scaling           standardise numbers (z-score); impute blanks with the median
 21  Feature Transformation    squares and ratios that make relationships linear
 22  Feature Selection         keep features that carry signal and are not redundant
 23  Feature Engineering       BMI, size interactions, distance from the typical body for a size
 24  Class Imbalance Handling  class weights (and, in Phase 7, decision thresholds)

Leakage rule: everything learned from data (medians, means, standard deviations,
category lists, per-size averages, which features to keep) is learned from the rows
that Phase 5 puts in the TRAINING set (same stratified split, same seed), never
from validation or test rows. Step 23 runs before step 22 because features must
exist before they can be selected; the report lists them in step order.

Output: reports/phase04_preprocessing.md, work/features.pkl
Run: backend/.venv/Scripts/python.exe -I ml/pipelines/size_fit_renttherunway/phase04_preprocessing.py
"""

from __future__ import annotations

import math
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from pipelines.common import store  # noqa: E402

store.setup()
import numpy as np  # noqa: E402

from common import fit_data as fd  # noqa: E402
from common.np_ml import LABELS, fit_preprocessor, stratified_split  # noqa: E402
from pipelines.common import charts, eda  # noqa: E402
from pipelines.common.report import PhaseReport  # noqa: E402

SEED = 42
SPLIT = (0.70, 0.15, 0.15)
CH = HERE / "charts"
CATEGORICAL = ["body_type", "category", "rented_for", "bust_cup"]
TOP_K = 25


def mul(a, b):
    return a * b if (a is not None and b is not None) else None


def anova_f(values, y) -> float:
    """One-way ANOVA F between the target classes (higher = more separation)."""
    v = np.array([np.nan if a is None else float(a) for a in values])
    ok = ~np.isnan(v)
    v, yy = v[ok], y[ok]
    k = len(np.unique(yy))
    grand = v.mean()
    ssb = sum(((yy == c).sum()) * (v[yy == c].mean() - grand) ** 2 for c in np.unique(yy))
    ssw = sum(((v[yy == c] - v[yy == c].mean()) ** 2).sum() for c in np.unique(yy))
    return float((ssb / (k - 1)) / (ssw / (len(v) - k))) if ssw > 0 else 0.0


def main() -> None:
    clean = store.load(HERE, "clean")
    rep = PhaseReport(HERE, 4, "RentTheRunway clothing fit", "phase04_preprocessing.py")
    y = np.array([LABELS.index(r["fit"]) for r in clean])
    tr, va, te = stratified_split(y, SPLIT, seed=SEED)
    rep.text(f"Training rows used to learn every statistic below: {len(tr):,} of {len(clean):,} "
             f"(the Phase 5 training split, seed {SEED}).")

    # ---------------- step 23 runs first (features must exist before selection)
    rep.step(23, note="Runs before step 22: a feature has to exist before it can be selected.")
    rows = []
    for r in clean:
        w, h, size, band = r["weight_lbs"], r["height_in"], r["size"], r["bust_band"]
        bmi = fd._bound("bmi", 703.0 * w / (h * h)) if (w and h) else None
        cup_num = fd.CUP_ORDINAL.get(r["bust_cup"]) if r["bust_cup"] else None
        rows.append({**r, "bmi": bmi, "cup_num": cup_num, "bust_vol": mul(band, cup_num),
                     "size_sq": size * size if size is not None else None, "size_x_weight": mul(size, w),
                     "size_x_bmi": mul(size, bmi), "size_x_bust": mul(size, band), "size_x_cup": mul(size, cup_num)})
    size_stats = fd.fit_size_stats(rows, tr)       # per-size average body, TRAINING rows only
    fd.apply_deviations(rows, size_stats)
    rep.table(["New feature", "Formula", "Why"], [
        ("bmi", "703 × weight / height²", "body shape in one number; weight alone mixes tall and heavy"),
        ("bust_vol", "bust band × cup number", "bust volume, not just band"),
        ("size_x_weight, size_x_bmi, size_x_bust, size_x_cup", "size × measurement",
         "fit depends on body and size together; linear models only see this through products"),
        ("dev_weight_lbs, dev_bmi, dev_bust_band, dev_cup_num", "measurement − average for the size chosen",
         "how far this body is from the typical body that rents this size (averages from training rows only)"),
    ])
    rep.text(f"Per-size averages were computed from {len(tr):,} training rows for {len(size_stats.get('weight_lbs', {}))} sizes "
             "and are saved with the model, so a shopper's input is compared with the same averages.")

    # ---------------- step 19
    rep.step(19)
    rep.text("**Ordinal encoding** for bust cup, because cups have a natural order (AA < A < B < ... < J):")
    rep.table(["Cup", "Number"], sorted(fd.CUP_ORDINAL.items(), key=lambda t: t[1]))
    vocab = {}
    for c in CATEGORICAL:
        cnt = Counter(rows[i][c] for i in tr if rows[i][c] is not None)
        vocab[c] = [k for k, _ in cnt.most_common(TOP_K)]
    rep.text(f"**One-hot encoding** for the other text columns: one 0/1 column per value. Only the {TOP_K} most common "
             "values in training get their own column; rare and blank values share an `other / missing` column, "
             "so an unseen value at prediction time never breaks the model.")
    rep.table(["Column", "Distinct values (train)", "Own column", "Into other / missing"],
              [(c, len(set(rows[i][c] for i in tr if rows[i][c] is not None)), len(vocab[c]),
                sum(1 for i in tr if rows[i][c] is None or rows[i][c] not in vocab[c])) for c in CATEGORICAL])

    # ---------------- step 21
    rep.step(21)
    ytr = y[tr]
    rows_t = []
    for name in ["weight_lbs", "bmi", "size"]:
        raw_v = [rows[i][name] for i in tr]
        logv = [math.log(v) if v and v > 0 else None for v in raw_v]
        s0, s1 = eda.numeric_summary(raw_v)["skew"], eda.numeric_summary(logv)["skew"]
        rows_t.append((name, round(s0, 2), round(s1, 2), round(anova_f(raw_v, ytr), 1), round(anova_f(logv, ytr), 1)))
    rep.table(["Feature", "Skew", "Skew after log", "F-score", "F-score after log"], rows_t)
    rep.text("A log transform reduces skew but does not increase how well the feature separates the classes "
             "(F-score), and tree models are unaffected by any order-preserving transform. So no log transform is "
             "applied. The transformations that do help are the **square** of size (`size_sq`, a curved effect: "
             "misfit rises at both ends of the size range, see Phase 2) and the **ratio** BMI.")

    # ---------------- step 22
    rep.step(22)
    numeric_all = [f for f in fd.NUMERIC_FEATURES]
    f_scores = {f: anova_f([rows[i][f] for i in tr], ytr) for f in numeric_all}
    names, corr = eda.pearson_matrix({f: [rows[i][f] for i in tr[:40000]] for f in numeric_all})
    selected, dropped = [], []
    for f in sorted(numeric_all, key=lambda f: -f_scores[f]):
        if f_scores[f] < 1.0:
            dropped.append((f, round(f_scores[f], 2), "no separation between classes (F < 1)"))
            continue
        twin = next((s for s in selected if abs(corr[names.index(f), names.index(s)]) > 0.97), None)
        if twin:
            dropped.append((f, round(f_scores[f], 2), f"near-copy of {twin} (|r| > 0.97)"))
            continue
        selected.append(f)
    numeric = [f for f in numeric_all if f in selected]
    rep.text("Rule (training rows only): drop a numeric feature if it does not separate the classes at all "
             "(ANOVA F < 1) or if it is almost a copy of a stronger feature (|r| > 0.97).")
    rep.table(["Numeric feature", "ANOVA F", "Kept"], [(f, round(f_scores[f], 1), f in selected)
                                                      for f in sorted(numeric_all, key=lambda f: -f_scores[f])])
    if dropped:
        rep.table(["Dropped", "F", "Reason"], dropped)
    cv = {c: eda.cramers_v([rows[i][c] for i in tr], [rows[i]["fit"] for i in tr]) for c in CATEGORICAL}
    rep.table(["Categorical feature", "Cramér's V with fit", "Kept"], [(c, round(v, 3), True) for c, v in cv.items()])
    rep.text("All four text columns are kept: their association is small but real, and one-hot columns cost "
             "little. Final input: " + f"{len(numeric)} numeric + {len(CATEGORICAL)} categorical columns.")
    charts.bars(list(sorted(f_scores, key=lambda f: -f_scores[f])), sorted(f_scores.values(), reverse=True),
                CH / "phase04_feature_scores.svg", "Feature selection: ANOVA F-score (training rows)",
                highlight={d[0] for d in dropped})
    rep.image("charts/phase04_feature_scores.svg", "feature scores")

    # ---------------- step 20
    rep.step(20)
    params = fit_preprocessor([rows[i] for i in tr], numeric, CATEGORICAL, top_k=TOP_K)
    rep.text("Each number is standardised, z = (x − mean) / std, after filling blanks with the median. Mean, std "
             "and median come from training rows only. Scaling matters for Logistic Regression, SVM, KNN and "
             "gradient descent (distance and step size depend on units); trees ignore it.")
    rep.table(["Feature", "Median (fills blanks)", "Mean", "Std"],
              [(f, p["median"], p["mean"], p["std"]) for f, p in params["numeric"].items()])
    rep.text(f"After encoding and scaling each rental becomes a vector of **{params['n_features']} numbers**.")

    # ---------------- step 24
    rep.step(24)
    counts = np.bincount(ytr, minlength=3)
    weights = len(ytr) / (3 * counts)
    rep.table(["Class", "Training rows", "Share", "Class weight"],
              [(LABELS[i], int(counts[i]), f"{100 * counts[i] / len(ytr):.1f}%", round(float(weights[i]), 3)) for i in range(3)])
    rep.text("With 73% 'fit', a model that always answers 'fit' is 73% accurate and useless. Options considered: "
             "undersampling 'fit' (throws away data), oversampling the minorities (duplicates rows, slower, overfits "
             "trees), and **class weights**: each training error on 'small' or 'large' counts about 2.4× more. "
             "Class weights are used, plus per-class decision thresholds tuned on the validation set in Phase 7. "
             "Models are judged on macro F1, which treats the three classes equally.")

    store.save(HERE, "features", {"rows": rows, "y": y, "numeric": numeric, "categorical": CATEGORICAL,
                                  "params": params, "size_stats": size_stats, "class_weights": weights.tolist(),
                                  "seed": SEED, "split": SPLIT, "label_maps": store.load(HERE, "label_maps")})
    rep.save("phase04_preprocessing.md")


if __name__ == "__main__":
    main()
