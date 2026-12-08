"""RentTheRunway · Phase 2: Exploratory Data Analysis (steps 6 to 12).

  6  Data Overview            structure and a few example rows
  7  Statistical Analysis     mean, median, mode, std, quartiles, skew
  8  Missing Values Analysis  what is missing, and does it relate to the target
  9  Duplicate Detection      exact copies and repeated rentals
 10  Outlier Detection        IQR rule and plausibility limits
 11  Data Visualization       charts in charts/
 12  Correlation Analysis     numeric correlations and categorical association with fit

Measurements are parsed from text for analysis only; nothing is changed here
(cleaning is Phase 3).

Output: reports/phase02_eda.md, charts/phase02_*.svg
Run: backend/.venv/Scripts/python.exe -I ml/pipelines/size_fit_renttherunway/phase02_eda.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from pipelines.common import store  # noqa: E402

store.setup()
import numpy as np  # noqa: E402

from common import fit_data as fd  # noqa: E402
from pipelines.common import charts, eda  # noqa: E402
from pipelines.common.report import PhaseReport  # noqa: E402

CH = HERE / "charts"
TARGET_NUM = {"small": -1, "fit": 0, "large": 1}


def parse(raw):
    """Numbers out of the text fields, without any cleaning (so outliers stay visible)."""
    cols = defaultdict(list)
    for r in raw:
        band, cup = fd._parse_bust(r.get("bust size"))
        cols["weight_lbs"].append(fd._parse_weight(r.get("weight")))
        cols["height_in"].append(fd._parse_height(r.get("height")))
        cols["age"].append(fd._num(r.get("age")))
        cols["size"].append(fd._num(r.get("size")))
        cols["bust_band"].append(band)
        cols["rating"].append(fd._num(r.get("rating")))
        cols["cup"].append(cup)
        cols["body_type"].append(fd._cat(r.get("body type")))
        cols["category"].append(fd._cat(r.get("category")))
        cols["rented_for"].append(fd._cat(r.get("rented for")))
        cols["fit"].append(fd._cat(r.get("fit")))
    return cols


def main() -> None:
    raw = store.load(HERE, "raw")
    rep = PhaseReport(HERE, 2, "RentTheRunway clothing fit", "phase02_eda.py")
    c = parse(raw)
    n = len(raw)
    numeric = ["weight_lbs", "height_in", "bust_band", "age", "size", "rating"]
    categorical = ["body_type", "category", "rented_for", "cup"]

    rep.step(6)
    rep.text(f"{n:,} rentals × 15 columns: 9 candidate inputs, 1 target (`fit`), 5 post-rental or id columns. "
             "Below, the first five rentals with measurements parsed from text.")
    rep.table(["weight (lb)", "height (in)", "bust", "age", "size", "body type", "category", "rented for", "fit"],
              [(c["weight_lbs"][i], c["height_in"][i], f"{c['bust_band'][i]}{c['cup'][i] or ''}", c["age"][i],
                c["size"][i], c["body_type"][i], c["category"][i], c["rented_for"][i], c["fit"][i]) for i in range(5)])

    rep.step(7)
    stats = {k: eda.numeric_summary(c[k]) for k in numeric}
    rep.table(["Feature", "Count", "Mean", "Median", "Mode", "Std", "Min", "Q1", "Q3", "Max", "Skew"],
              [(k, s["count"], s["mean"], s["median"], s["mode"], s["std"], s["min"], s["q1"], s["q3"], s["max"], s["skew"])
               for k, s in stats.items()])
    cats = {k: eda.categorical_summary(c[k]) for k in categorical}
    rep.table(["Feature", "Count", "Distinct", "Mode", "Mode share", "Top values"],
              [(k, s["count"], s["unique"], s["mode"], f"{100 * s['mode_share']:.1f}%",
                ", ".join(f"{v} ({m:,})" for v, m in s["top"][:4])) for k, s in cats.items()])
    rep.text(f"Median renter: {stats['weight_lbs']['median']:.0f} lb, {stats['height_in']['median']:.0f} in, "
             f"age {stats['age']['median']:.0f}, size {stats['size']['median']:.0f}. Ratings are heavily skewed to the "
             f"top (median {stats['rating']['median']:.0f} of 10).")

    rep.step(8)
    miss = eda.missing_table({k: c[k] for k in numeric[:-1] + categorical})
    rep.table(["Feature", "Missing", "Share"], [(k, m, f"{100 * s:.1f}%") for k, m, s in miss])
    charts.bars([k for k, m, _ in miss if m], [100 * s for _, m, s in miss if m], CH / "phase02_missing.svg",
                "Missing values by feature (%)", value_fmt=lambda v: f"{v:.1f}%")
    rep.image("charts/phase02_missing.svg", "missing values")
    # Is missingness related to the outcome?
    rows = []
    overall = Counter(c["fit"])
    for k in ["weight_lbs", "bust_band", "body_type"]:
        m = Counter(f for f, v in zip(c["fit"], c[k]) if v is None)
        tot = sum(m.values())
        rows.append((k, tot, f"{100 * m['small'] / tot:.1f}%", f"{100 * m['large'] / tot:.1f}%"))
    rows.append(("(all rentals)", n, f"{100 * overall['small'] / n:.1f}%", f"{100 * overall['large'] / n:.1f}%"))
    rep.table(["Rows missing", "Rows", "Share 'small'", "Share 'large'"], rows)
    rep.text("Missing rows have about the same outcome mix as all rentals, so blanks look random rather than "
             "tied to fit. That supports filling them (Phase 3 and 4) instead of dropping 16% of the data.")

    rep.step(9)
    exact = n - len({json.dumps(r, sort_keys=True) for r in raw})
    same_rental = n - len({(r.get("user_id"), r.get("item_id"), r.get("review_date")) for r in raw})
    inputs = ["weight_lbs", "height_in", "bust_band", "cup", "age", "size", "body_type", "category", "rented_for", "fit"]
    same_inputs = n - len({tuple(c[k][i] for k in inputs) for i in range(n)})
    users = Counter(r.get("user_id") for r in raw)
    rep.table(["Check", "Rows", "Meaning"], [
        ("Exact duplicates (every column equal)", exact, "the same record stored twice"),
        ("Same user, item and review date", same_rental, "likely the same rental entered twice"),
        ("Same model inputs and target", same_inputs, "different rentals the model cannot tell apart"),
        ("Customers with more than one rental", sum(1 for v in users.values() if v > 1), "normal: repeat customers"),
    ])
    rep.text("Phase 3 removes the exact copies and the rows identical on every model input and target, so the "
             "same example cannot sit in both the training and the test split.")

    rep.step(10)
    rows = []
    for k in ["weight_lbs", "height_in", "bust_band", "age", "size"]:
        lo, hi, n_out, m = eda.iqr_bounds(c[k])
        blo, bhi = fd.BOUNDS[{"bust_band": "bust_band"}.get(k, k)]
        implausible = sum(1 for v in c[k] if v is not None and not blo <= v <= bhi)
        ex = sorted({v for v in c[k] if v is not None and not blo <= v <= bhi})[:6]
        rows.append((k, f"{lo:.1f} to {hi:.1f}", n_out, f"{blo} to {bhi}", implausible, ", ".join(f"{v:g}" for v in ex)))
    rep.table(["Feature", "IQR fence (1.5×)", "Outside IQR", "Plausible range", "Implausible", "Implausible examples"], rows)
    rep.text("Values outside the IQR fence are mostly real people (tall, heavy, petite) and stay. Only values that "
             "cannot be right (age 0 or 117, 50 lb adults) are treated as errors in Phase 3.")

    rep.step(11)
    charts.bars(["fit", "small", "large"], [overall["fit"], overall["small"], overall["large"]], CH / "phase02_target.svg",
                "Target: fit outcome (rentals)", horizontal=False)
    rep.image("charts/phase02_target.svg", "target distribution")
    for k, label in [("weight_lbs", "weight (lb)"), ("height_in", "height (in)"), ("age", "age"), ("size", "size rented")]:
        charts.histogram(c[k], CH / f"phase02_hist_{k}.svg", f"Distribution of {label}", xlabel=label)
        rep.image(f"charts/phase02_hist_{k}.svg", label)
    by_size = defaultdict(Counter)
    for s, f in zip(c["size"], c["fit"]):
        if s is not None:
            by_size[int(s) // 4 * 4][f] += 1
    keys = [k for k in sorted(by_size) if sum(by_size[k].values()) >= 500]
    charts.lines({"small %": [100 * by_size[k]["small"] / sum(by_size[k].values()) for k in keys],
                  "large %": [100 * by_size[k]["large"] / sum(by_size[k].values()) for k in keys]},
                 CH / "phase02_fit_by_size.svg", "Share too small / too large by size rented", xlabel="size band",
                 ylabel="% of rentals", x_values=[f"{k}-{k+3}" for k in keys])
    rep.image("charts/phase02_fit_by_size.svg", "fit by size")
    top_cat = Counter(c["category"]).most_common(12)
    charts.bars([k for k, _ in top_cat], [v for _, v in top_cat], CH / "phase02_categories.svg", "Rentals by garment category (top 12)")
    rep.image("charts/phase02_categories.svg", "categories")
    bt = defaultdict(Counter)
    for b, f in zip(c["body_type"], c["fit"]):
        bt[b or "(missing)"][f] += 1
    order = sorted(bt, key=lambda b: -sum(bt[b].values()))
    charts.bars(order, [100 * (bt[b]["small"] + bt[b]["large"]) / sum(bt[b].values()) for b in order],
                CH / "phase02_misfit_by_body.svg", "Share that did not fit, by body type (%)", value_fmt=lambda v: f"{v:.1f}%")
    rep.image("charts/phase02_misfit_by_body.svg", "misfit by body type")

    rep.step(12)
    tnum = [TARGET_NUM.get(f) for f in c["fit"]]
    tabs = [abs(t) if t is not None else None for t in tnum]
    names, mat = eda.pearson_matrix({**{k: c[k] for k in ["weight_lbs", "height_in", "bust_band", "age", "size"]},
                                     "fit (small -1, large +1)": tnum, "did not fit (0/1)": tabs})
    charts.heatmap(names, mat, CH / "phase02_correlation.svg", "Pearson correlation (pairwise complete)")
    rep.image("charts/phase02_correlation.svg", "correlation heatmap")
    pairs = sorted(((names[i], names[j], mat[i, j]) for i in range(len(names)) for j in range(i + 1, len(names))),
                   key=lambda t: -abs(t[2]))
    rep.table(["Feature A", "Feature B", "Pearson r"],
              [(a, b, round(r, 3)) for a, b, r in pairs if "fit" not in a + b][:6])
    ti, di = names.index("fit (small -1, large +1)"), names.index("did not fit (0/1)")
    rep.table(["Feature", "r with fit direction", "r with did-not-fit"],
              [(names[i], round(mat[i, ti], 3), round(mat[i, di], 3)) for i in range(len(names) - 2)])
    rep.table(["Categorical feature", "Cramér's V with fit"],
              [(k, round(eda.cramers_v(c[k], c["fit"]), 3)) for k in categorical])
    rep.text("Body measurements are strongly related to each other (weight, bust and size move together) but each "
             "is only weakly related to fit on its own. Fit depends on the **mismatch** between a body and the size "
             "chosen, which is why Phase 4 engineers interaction and deviation features rather than relying on "
             "raw measurements.")

    rep.save("phase02_eda.md")


if __name__ == "__main__":
    main()
