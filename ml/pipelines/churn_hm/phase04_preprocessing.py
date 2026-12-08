"""H&M · Phase 4: Data Preprocessing (steps 19 to 24).

 19  Categorical Encoding      one-hot club status and newsletter frequency
 20  Feature Scaling           standardise with training statistics
 21  Feature Transformation    log(1 + x) of the long-tailed counts and amounts
 22  Feature Selection         drop features that are redundant or unrelated to the label
 23  Feature Engineering       one row per customer at the cutoff + rhythm features + the churn label
 24  Class Imbalance Handling  17% positives -> class weights

Run order: 23, 21, 22, 20, 19, 24 (features must exist first); the report lists 19 to 24.

Cutoff 2020-07-25. Features describe each customer's purchases BEFORE it; the label is
"bought again in the 30 days after it" (2020-07-25 to 2020-08-23). A later cutoff (2020-08-24)
is kept aside for the out-of-time check in Phase 10.
1.3 million customers are too many for the from-scratch NumPy models to tune in reasonable time,
so a stratified random sample of 100,000 customers is used (same label share); the split is made
here with the same seed as Phase 5 so every statistic comes from training customers only.
Output: reports/phase04_preprocessing.md, charts/phase04_*.svg, work/features.pkl
Run: backend/.venv/Scripts/python.exe -I ml/pipelines/churn_hm/phase04_preprocessing.py   (about 2 minutes)
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from pipelines.common import store  # noqa: E402

store.setup()
import numpy as np  # noqa: E402

import hm_lib as H  # noqa: E402
from common.np_ml import fit_preprocessor, stratified_split, transform  # noqa: E402
from pipelines.common import charts, eda  # noqa: E402
from pipelines.common.report import PhaseReport  # noqa: E402

CH = HERE / "charts"
CUTOFF = "2020-07-25"
N_SAMPLE = 100_000
SEED = 42
SPLIT = (0.70, 0.15, 0.15)
BINARY = {"age_missing", "club_active", "fashion_news", "active_flag", "one_timer"}


def stratified_sample(idx_label: np.ndarray, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y = idx_label[:, 1]
    take = []
    for c in (0, 1):
        pool = idx_label[y == c, 0]
        take.append(rng.choice(pool, int(round(n * (y == c).mean())), replace=False))
    return np.sort(np.concatenate(take))


def main() -> None:
    rep = PhaseReport(HERE, 4, "H&M customer churn", "phase04_preprocessing.py")

    # ------------------------------------------------------------- 23
    rep.step(23)
    all_lab = H.label_of(CUTOFF)
    keep = set(stratified_sample(all_lab, N_SAMPLE, SEED).tolist())
    profiles = H.read_profiles()
    rows = [H.engineer(r, profiles) for r in H.read_table(CUTOFF, keep)]
    y = np.array([int(r[H.LABEL]) for r in rows])
    rep.kv([("Cutoff", CUTOFF), ("Label window", "2020-07-25 to 2020-08-23 (30 days)"),
            ("History used", "2018-09-20 to the day before the cutoff"),
            ("Customers with history (full table)", len(all_lab)),
            ("Bought again, full table", f"{100 * all_lab[:, 1].mean():.2f}%"),
            ("Stratified sample", len(rows)), ("Bought again, sample", f"{100 * y.mean():.2f}%")])
    rep.text("The cleaned transactions are turned into **one row per customer** (by "
             "`ml/data_cleaning/hm/step4_customer_features.py`, a full pass over the 28.7 million lines). The label is "
             "**churn**: a customer who does *not* buy in the 30 days after the cutoff. The model predicts "
             "P(buys again); 1 − P is the churn risk. Features use only purchases before the cutoff, so the answer "
             "cannot leak into the inputs; the three *_next_4w columns are outcomes and are never used as features.")
    rep.table(["Feature (from the customer table)", "Meaning"], [
        ("recency_days", "days since the last purchase"), ("tenure_days", "days since the first purchase"),
        ("visits", "days with a purchase"), ("units / spend", "items and money spent"),
        ("avg_units_per_visit / avg_price", "basket size, price level"), ("online_share", "share of items bought online"),
        ("visits_last_8w / spend_last_8w", "activity in the 8 weeks before the cutoff"),
        ("age, age_missing, club_active, fashion_news, active_flag", "profile")])
    rep.text("Five features are **engineered** on top, because churn is about a customer's own rhythm:")
    rep.table(["New feature", "Definition"], list(H.ENGINEERED.items()))
    rep.text("`days_since_per_gap` is undefined for one-time buyers (no gap between purchases); it is left blank, "
             "filled with the training median in step 20, and `one_timer` = 1 tells the model why.")
    tr, va, te = stratified_split(y, SPLIT, seed=SEED)
    train_rows = [rows[i] for i in tr]
    rep.text(f"Split now (same seed as Phase 5): {len(tr):,} / {len(va):,} / {len(te):,} customers. Later steps learn "
             "only from the training customers.")

    numeric_all = H.BASE_NUMERIC + list(H.ENGINEERED)

    # ------------------------------------------------------------- 21
    rep.step(21)
    skew_rows, skewed = [], []
    for k in numeric_all:
        if k in BINARY:
            continue
        raw_v = [r[k] for r in train_rows if r[k] is not None]
        s0 = eda.numeric_summary(raw_v)["skew"]
        s1 = eda.numeric_summary([H.slog(v) for v in raw_v])["skew"]
        use = abs(s0) > 2 and abs(s1) < abs(s0)
        skew_rows.append((k, round(s0, 2), round(s1, 2), "log(1 + x)" if use else "keep"))
        if use:
            skewed.append(k)
    rep.table(["Feature", "Skew (training)", "Skew after log(1 + x)", "Decision"], skew_rows)
    charts.histogram([r["spend"] for r in train_rows], CH / "phase04_spend_raw.svg", "Spend per customer, raw",
                     xlabel="spend (H&M units)", clip_pct=99)
    charts.histogram([H.slog(r["spend"]) for r in train_rows], CH / "phase04_spend_log.svg",
                     "Spend per customer, log(1 + x)", xlabel="log(1 + spend)", clip_pct=None)
    rep.image("charts/phase04_spend_raw.svg", "raw spend")
    rep.image("charts/phase04_spend_log.svg", "log spend")
    rep.text("Rule: a continuous feature with |skew| > 2 is log-transformed when that makes it more symmetric. "
             f"Transformed: **{', '.join(skewed)}**. Counts and amounts have long right tails (a few customers buy "
             "hundreds of times); without the log they would dominate the distances of KNN and the gradients of the "
             "linear models.")
    for r in rows:
        for k in skewed:
            r[k] = H.slog(r[k])

    # ------------------------------------------------------------- 22
    rep.step(22)
    Xn = np.array([[np.nan if r[k] is None else r[k] for k in numeric_all] for r in train_rows], dtype=float)
    ytr = y[tr]
    rel = []
    for j, k in enumerate(numeric_all):
        col = Xn[:, j]
        ok = ~np.isnan(col)
        rel.append((k, float(np.corrcoef(col[ok], ytr[ok])[0, 1]), col[ok][ytr[ok] == 0].mean(), col[ok][ytr[ok] == 1].mean()))
    names, mat = eda.pearson_matrix({k: [None if v != v else v for v in Xn[:, j]] for j, k in enumerate(numeric_all)})
    charts.heatmap(names, mat, CH / "phase04_correlation.svg", "Correlation between customer features (training)")
    rep.image("charts/phase04_correlation.svg", "feature correlation")
    strength = {k: abs(r_) for k, r_, _, _ in rel}
    drop, why = set(), {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if abs(mat[i, j]) > 0.9:
                weak, strong = (names[i], names[j]) if strength[names[i]] < strength[names[j]] else (names[j], names[i])
                if strong not in drop:
                    drop.add(weak)
                    why[weak] = f"r = {mat[i, j]:.2f} with {strong}"
    for k, s in strength.items():
        if s < 0.02 and k not in drop:
            drop.add(k)
            why[k] = f"|r| with label = {s:.3f}"
    rep.table(["Feature", "Correlation with 'bought again'", "Mean if churned", "Mean if bought", "Decision"],
              [(k, round(r_, 3), round(m0, 3), round(m1, 3), f"drop ({why[k]})" if k in drop else "keep")
               for k, r_, m0, m1 in sorted(rel, key=lambda t: -abs(t[1]))])
    numeric = [k for k in numeric_all if k not in drop]
    rep.text("Rule: drop a feature that is more than 0.9 correlated with a feature more related to the label (it "
             "repeats the same information), or that is almost unrelated to the label (|r| < 0.02). "
             + (f"Dropped: **{', '.join(sorted(drop))}**. " if drop else "Nothing met the rule. ")
             + "Recent activity and recency carry most of the signal, as expected for churn.")

    # ------------------------------------------------------------- 20 + 19
    params = fit_preprocessor(train_rows, numeric, H.CATEGORICAL, top_k=6)
    rep.step(20)
    rep.table(["Feature", "Median (fills blanks)", "Mean", "Std"],
              [(k, round(params["numeric"][k]["median"], 4), round(params["numeric"][k]["mean"], 4),
                round(params["numeric"][k]["std"], 4)) for k in numeric])
    rep.text("z = (x − mean) / std with the **training** mean and std; validation, test and the later cutoff use "
             "the same numbers. Needed by KNN, SVM and the gradient-descent models; harmless for trees.")
    rep.step(19)
    rep.table(["Categorical column", "One-hot columns"], [(c, ", ".join(params["categorical"][c])) for c in H.CATEGORICAL])
    rep.text("`club_member_status` (ACTIVE, PRE-CREATE, LEFT CLUB, UNKNOWN) and `fashion_news_frequency` (NONE, "
             "Regularly, Monthly) have no order, so each value becomes its own 0/1 column; an extra 'other' column "
             "catches values never seen in training. The 0/1 profile flags are already one-hot encodings of yes/no.")
    X = transform(rows, params)
    rep.kv([("Model inputs", X.shape[1]), ("Rows", X.shape[0])])

    # ------------------------------------------------------------- 24
    rep.step(24)
    counts = np.bincount(ytr, minlength=2)
    cw = (len(ytr) / (2 * counts)).tolist()
    rep.table(["Class", "Training customers", "Share", "Class weight"],
              [("churned: no purchase (0)", int(counts[0]), f"{100 * counts[0] / len(ytr):.1f}%", round(cw[0], 3)),
               ("bought again (1)", int(counts[1]), f"{100 * counts[1] / len(ytr):.1f}%", round(cw[1], 3))])
    rep.text(f"Only {100 * counts[1] / len(ytr):.0f}% buy again, so a model that always says 'churned' is "
             f"{100 * counts[0] / len(ytr):.0f}% accurate and useless. Each training customer gets a **class weight** "
             "n / (2 × class count) so both classes count equally in the loss, and the decision threshold is tuned on "
             "validation in Phase 7. No customer is thrown away (undersampling) or copied (oversampling).")

    store.save(HERE, "features", {"rows": rows, "X": X, "y": y, "numeric": numeric, "categorical": H.CATEGORICAL,
                                  "params": params, "class_weights": cw, "split_idx": (tr, va, te), "cutoff": CUTOFF,
                                  "skewed": skewed, "dropped": sorted(drop), "n_full": int(len(all_lab)),
                                  "full_rate": float(all_lab[:, 1].mean())})
    rep.save("phase04_preprocessing.md")


if __name__ == "__main__":
    main()
