"""Online Retail II · Phase 4: Data Preprocessing (steps 19 to 24).

 19  Categorical Encoding       one-hot encode country
 20  Feature Scaling            standardise numbers (mean 0, std 1), learned on training customers only
 21  Feature Transformation     log transform of the heavily skewed counts and amounts
 22  Feature Selection          drop features that add nothing or duplicate another
 23  Feature Engineering        one row per customer: recency, frequency, spend, returns... + the label
 24  Class Imbalance Handling   class weights

Run order: 23 (the features must exist first), 21, 22, 20, 19, 24. The report lists 19 to 24.

The label: did the customer buy again in the 90 days after the cutoff date? Features use only
invoices before the cutoff, so nothing from the answer leaks into the inputs.

Leakage rule: every statistic is learned from the training customers of the 70/15/15 split
that Phase 5 reports (same seed), never from validation or test customers.
Output: reports/phase04_preprocessing.md, charts/phase04_*.svg, work/features.pkl
Run: backend/.venv/Scripts/python.exe -I ml/pipelines/buy_again_online_retail/phase04_preprocessing.py
"""

from __future__ import annotations

import math
import sys
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from pipelines.common import store  # noqa: E402

store.setup()
import numpy as np  # noqa: E402

from common.np_ml import fit_preprocessor, stratified_split, transform  # noqa: E402
from pipelines.common import charts, eda  # noqa: E402
from pipelines.common.report import PhaseReport  # noqa: E402

CH = HERE / "charts"
EXCEL_EPOCH = datetime(1899, 12, 30)
HORIZON = 90          # days after the cutoff in which a purchase counts as "came back"
SEED = 42
SPLIT = (0.70, 0.15, 0.15)
FEATURES = [
    # name, definition
    ("recency_days", "days from the customer's last purchase to the cutoff"),
    ("frequency", "number of separate purchases (invoices, returns excluded)"),
    ("monetary", "net spend in £ (purchases minus returns)"),
    ("avg_basket", "average £ per purchase"),
    ("avg_items", "average units per purchase"),
    ("n_products", "number of different products bought"),
    ("tenure_days", "days from the first purchase to the cutoff"),
    ("days_between", "average days between purchases (tenure / (frequency − 1))"),
    ("return_rate", "share of spend that was returned"),
    ("purchases_last_90", "purchases in the 90 days before the cutoff"),
    ("bought_same_season_last_year", "1 if they bought in the same 90-day window one year earlier"),
    ("country", "customer's country (categorical)"),
]
SKEWED = ["frequency", "monetary", "avg_basket", "avg_items", "n_products", "days_between", "purchases_last_90"]


def slog(x):
    return None if x is None else math.copysign(math.log1p(abs(x)), x)


def main() -> None:
    c = store.load(HERE, "clean")
    rep = PhaseReport(HERE, 4, "Online Retail II customer repeat purchase", "phase04_preprocessing.py")
    day = c["day"]
    last_day = float(np.floor(day.max()))
    cutoff = last_day - HORIZON + 1
    as_date = lambda d: (EXCEL_EPOCH + timedelta(days=float(d))).strftime("%Y-%m-%d")  # noqa: E731

    # ------------------------------------------------------------- 23
    rep.step(23)
    cust = defaultdict(lambda: {"inv": set(), "inv_ret": set(), "first": 1e9, "last": -1e9, "gross": 0.0, "ret": 0.0,
                                "units": 0.0, "products": set(), "recent": set(), "season": False, "country": None,
                                "future": False})
    for i in range(len(day)):
        cid = c["customer_id"][i]
        if not cid:
            continue
        d = day[i]
        k = cust[cid]
        if d >= cutoff:
            if d < cutoff + HORIZON and not c["is_return"][i]:
                k["future"] = True
            continue
        v = c["quantity"][i] * c["price"][i]
        k["country"] = c["country"][i]
        if c["is_return"][i]:
            k["ret"] += -v
            continue
        k["inv"].add(c["invoice"][i])
        k["gross"] += v
        k["units"] += c["quantity"][i]
        k["products"].add(c["stock_code"][i])
        k["first"], k["last"] = min(k["first"], d), max(k["last"], d)
        if d >= cutoff - 90:
            k["recent"].add(c["invoice"][i])
        if cutoff - 365 <= d < cutoff - 365 + HORIZON:
            k["season"] = True
    rows = []
    for cid, k in cust.items():
        f = len(k["inv"])
        if f == 0:
            continue  # only returns or only purchases after the cutoff: no history to learn from
        tenure = cutoff - k["first"]
        rows.append({
            "customer_id": cid,
            "recency_days": float(cutoff - k["last"]),
            "frequency": float(f),
            "monetary": k["gross"] - k["ret"],
            "avg_basket": k["gross"] / f,
            "avg_items": k["units"] / f,
            "n_products": float(len(k["products"])),
            "tenure_days": float(tenure),
            "days_between": float(tenure / (f - 1)) if f > 1 else None,
            "return_rate": min(1.0, k["ret"] / k["gross"]) if k["gross"] > 0 else 0.0,
            "purchases_last_90": float(len(k["recent"])),
            "bought_same_season_last_year": float(k["season"]),
            "country": k["country"],
            "target": int(k["future"]),
        })
    rows.sort(key=lambda r: r["customer_id"])
    y = np.array([r["target"] for r in rows])
    rep.kv([("Cutoff date", as_date(cutoff)), ("Label window", f"{as_date(cutoff)} to {as_date(last_day)} ({HORIZON} days)"),
            ("History used for features", f"{as_date(day.min())} to the day before the cutoff"),
            ("Customers with history before the cutoff", len(rows)),
            ("Of whom bought again in the window", f"{int(y.sum()):,} ({100 * y.mean():.1f}%)")])
    rep.text("The invoice lines are turned into **one row per customer**. The features are the classic "
             "**RFM** (recency, frequency, monetary) measures of customer analytics plus a few more:")
    rep.table(["Feature", "Definition"], FEATURES)
    rep.text("`days_between` is undefined for one-time buyers (they have no gap between purchases); it is left "
             "blank and filled with the training median in step 20, and `frequency` = 1 tells the model these "
             "customers are one-timers. Guest lines (no customer id) cannot be attached to anyone and are not used.")
    rep.table(["customer", "recency", "freq", "£ net", "£/basket", "products", "tenure", "return rate", "country", "came back"],
              [(r["customer_id"], r["recency_days"], r["frequency"], round(r["monetary"], 2), round(r["avg_basket"], 2),
                r["n_products"], r["tenure_days"], round(r["return_rate"], 3), r["country"], r["target"]) for r in rows[:6]])

    tr, va, te = stratified_split(y, SPLIT, seed=SEED)
    train_rows = [rows[i] for i in tr]
    rep.text(f"The customers are split now (same seed as Phase 5: {len(tr):,} train / {len(va):,} validation / "
             f"{len(te):,} test) so that every later step learns only from the **training** customers.")

    # ------------------------------------------------------------- 21 (before 20: scaling happens after the log)
    rep.step(21)
    skew_rows = []
    for k in SKEWED:
        raw_v = [r[k] for r in train_rows if r[k] is not None]
        before = eda.numeric_summary(raw_v)["skew"]
        after = eda.numeric_summary([slog(v) for v in raw_v])["skew"]
        skew_rows.append((k, round(before, 2), round(after, 2)))
    rep.table(["Feature", "Skew before", "Skew after log(1 + x)"], skew_rows)
    for r in rows:
        for k in SKEWED:
            r[k] = slog(r[k])
    charts.histogram([math.expm1(r["monetary"]) for r in train_rows if r["monetary"] is not None and r["monetary"] > 0],
                     CH / "phase04_monetary_raw.svg", "Net spend per customer (£), raw", xlabel="£", clip_pct=98)
    charts.histogram([r["monetary"] for r in train_rows], CH / "phase04_monetary_log.svg",
                     "Net spend per customer, log(1 + £)", xlabel="log(1 + £)", clip_pct=None)
    rep.image("charts/phase04_monetary_raw.svg", "raw spend")
    rep.image("charts/phase04_monetary_log.svg", "log spend")
    rep.text("Counts and amounts have a long right tail (a few wholesale customers spend 100× the median). "
             "**log(1 + x)** (sign kept for the rare negative net spend) pulls the tail in, so distance-based models "
             "(KNN, SVM) and gradient descent are not dominated by a handful of customers. Recency, tenure, return "
             "rate and the 0/1 flag are not skewed enough to need it.")

    numeric_all = [k for k, _ in FEATURES if k != "country"]

    # ------------------------------------------------------------- 22
    rep.step(22)
    Xn = np.array([[np.nan if r[k] is None else r[k] for k in numeric_all] for r in train_rows], dtype=float)
    ytr = y[tr]
    rel = []
    for j, k in enumerate(numeric_all):
        col = Xn[:, j]
        ok = ~np.isnan(col)
        r_ = float(np.corrcoef(col[ok], ytr[ok])[0, 1])
        m1, m0 = col[ok][ytr[ok] == 1].mean(), col[ok][ytr[ok] == 0].mean()
        rel.append((k, r_, m0, m1))
    names, mat = eda.pearson_matrix({k: [None if v != v else v for v in Xn[:, j]] for j, k in enumerate(numeric_all)})
    charts.heatmap(names, mat, CH / "phase04_correlation.svg", "Correlation between customer features (training)")
    rep.image("charts/phase04_correlation.svg", "feature correlation")
    strength = {k: abs(r_) for k, r_, _, _ in rel}
    drop = set()
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if abs(mat[i, j]) > 0.9:
                weaker = names[i] if strength[names[i]] < strength[names[j]] else names[j]
                drop.add(weaker)
    drop |= {k for k, s in strength.items() if s < 0.02}
    rep.table(["Feature", "Correlation with 'came back'", "Mean if not back", "Mean if back", "Decision"],
              [(k, round(r_, 3), round(m0, 3), round(m1, 3), "drop" if k in drop else "keep")
               for k, r_, m0, m1 in sorted(rel, key=lambda t: -abs(t[1]))])
    numeric = [k for k in numeric_all if k not in drop]
    rep.text("Rule: drop a feature if it is almost unrelated to the label (|r| < 0.02), or if it is more than 0.9 "
             "correlated with another feature that is more related to the label (it repeats the same information). "
             + (f"Dropped: **{', '.join(sorted(drop))}**." if drop else "Nothing met the rule, so all features stay.")
             + " Recency and frequency carry the most signal, as the retention literature expects.")

    # ------------------------------------------------------------- 20 + 19
    params = fit_preprocessor(train_rows, numeric, ["country"], top_k=8)
    rep.step(20)
    rep.table(["Feature", "Median (fills blanks)", "Mean", "Std"],
              [(k, round(params["numeric"][k]["median"], 3), round(params["numeric"][k]["mean"], 3),
                round(params["numeric"][k]["std"], 3)) for k in numeric])
    rep.text("Standardisation z = (x − mean) / std, with the mean and std of the **training** customers. Needed by "
             "KNN (distances), SVM and the gradient-descent models (equal step sizes); harmless for the trees.")
    rep.step(19)
    rep.text(f"`country` becomes {len(params['categorical']['country'])} 0/1 columns: the "
             f"{len(params['categorical']['country']) - 1} most common countries among training customers plus one "
             "'other' column for every remaining or unseen country (one-hot encoding; there is no order between "
             "countries, so a single number code would invent one).")
    rep.table(["One-hot column"], [(v,) for v in params["categorical"]["country"]])
    X = transform(rows, params)

    # ------------------------------------------------------------- 24
    rep.step(24)
    counts = np.bincount(ytr, minlength=2)
    cw = (len(ytr) / (2 * counts)).tolist()
    rep.table(["Class", "Training customers", "Share", "Class weight"],
              [("did not come back (0)", int(counts[0]), f"{100 * counts[0] / len(ytr):.1f}%", round(cw[0], 3)),
               ("came back (1)", int(counts[1]), f"{100 * counts[1] / len(ytr):.1f}%", round(cw[1], 3))])
    rep.text("The classes are moderately imbalanced. Rather than throwing customers away (undersampling) or "
             "inventing copies (oversampling), each training customer gets a **class weight** n / (2 × class count), "
             "so both classes count equally in the loss. The decision threshold is also tuned on validation in "
             "Phase 7.")

    store.save(HERE, "features", {"rows": rows, "X": X, "y": y, "numeric": numeric, "categorical": ["country"],
                                  "params": params, "class_weights": cw, "split_idx": (tr, va, te),
                                  "cutoff": as_date(cutoff), "horizon": HORIZON, "skewed": SKEWED, "dropped": sorted(drop)})
    rep.save("phase04_preprocessing.md")


if __name__ == "__main__":
    main()
