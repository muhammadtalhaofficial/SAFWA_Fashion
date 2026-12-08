"""H&M · Phase 2: Exploratory Data Analysis (steps 6 to 12).

  6  Dataset Overview          first rows of the three files, what one row is
  7  Statistical Analysis      mean, median, mode, std, quartiles, skew
  8  Missing Value Analysis    which columns have blanks and why
  9  Duplicate Detection       repeated ids, repeated transaction lines
 10  Outlier Detection         IQR fences on price (per product type), age range
 11  Data Visualization        sales over time, ages, product groups, channels
 12  Correlation Analysis      customer flags, transaction columns

Nothing is changed here; findings feed the cleaning rules of Phase 3.
Transaction statistics use the systematic sample of Phase 1 (every 25th row, about 1.27 million rows);
full-data counts (missing values, exact duplicates) come from the full pass of
ml/data_cleaning/hm/step1_profile_raw.py and are labelled "full data".
Output: reports/phase02_eda.md, charts/phase02_*.svg
Run: backend/.venv/Scripts/python.exe -I ml/pipelines/churn_hm/phase02_eda.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from pipelines.common import store  # noqa: E402

store.setup()
import numpy as np  # noqa: E402

from pipelines.common import charts, eda  # noqa: E402
from pipelines.common.report import PhaseReport  # noqa: E402

CH = HERE / "charts"
PROFILE = store.ML / "data_cleaning" / "hm" / "reports" / "hm_01_raw_profile.json"


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def main() -> None:
    raw = store.load(HERE, "raw")
    cust, arts, tx, every = raw["customers"], raw["articles"], raw["tx_sample"], raw["sample_every"]
    prof = json.loads(PROFILE.read_text(encoding="utf-8"))
    rep = PhaseReport(HERE, 2, "H&M customer churn", "phase02_eda.py")
    art_by_id = {a["article_id"]: a for a in arts}
    price = np.array([fnum(v) for v in tx["price"]])
    age = np.array([fnum(v) for v in cust["age"]])
    days = np.array([(date.fromisoformat(d) - date(2018, 9, 20)).days for d in tx["t_dat"]])
    online = np.array([v == "2" for v in tx["sales_channel_id"]])
    group = [art_by_id.get(a, {}).get("product_group_name", "?") for a in tx["article_id"]]

    # ------------------------------------------------------------- 6
    rep.step(6)
    rep.text(f"Three tables. **transactions**: one row is one item bought by one customer on one day "
             f"({raw['n_tx']:,} rows). **customers**: one row per member ({len(cust['age']):,}). **articles**: one row "
             f"per product colourway ({len(arts):,}). They join on customer_id and article_id.")
    rep.table(["t_dat", "customer (first 16 chars)", "article_id", "price", "channel"],
              [(tx["t_dat"][i], tx["customer"][i], tx["article_id"][i], round(price[i], 5), tx["sales_channel_id"][i])
               for i in range(5)])
    rep.table(["age", "FN", "Active", "club_member_status", "fashion_news_frequency"],
              [tuple(cust[c][i] for c in ("age", "FN", "Active", "club_member_status", "fashion_news_frequency"))
               for i in range(5)])
    rep.table(["article_id", "prod_name", "product_type_name", "product_group_name", "colour_group_name", "index_group_name"],
              [tuple(a[c] for c in ("article_id", "prod_name", "product_type_name", "product_group_name",
                                    "colour_group_name", "index_group_name")) for a in arts[:5]])
    pt = prof["transactions"]
    rep.kv([("Date range (full data)", f"{pt['date_range'][0]} to {pt['date_range'][1]} ({pt['days_covered']} days)"),
            ("Products (product_code)", prof["articles"]["unique_products (product_code)"]),
            ("Distinct customers in the sample", len(set(tx["customer"]))),
            ("Hashed postal codes", raw["n_postal"])])

    # ------------------------------------------------------------- 7
    rep.step(7)
    stats = {"price (sample)": eda.numeric_summary(price.tolist()),
             "age (customers)": eda.numeric_summary(age[~np.isnan(age)].tolist())}
    per_cust = Counter(tx["customer"])
    stats["rows per customer (sample)"] = eda.numeric_summary(list(per_cust.values()))
    rep.table(["Feature", "Count", "Mean", "Median", "Mode", "Std", "Min", "Q1", "Q3", "Max", "Skew"],
              [(k, s["count"], s["mean"], s["median"], s["mode"], s["std"], s["min"], s["q1"], s["q3"], s["max"], s["skew"])
               for k, s in stats.items()])
    cats = {"club_member_status": cust["club_member_status"], "fashion_news_frequency": cust["fashion_news_frequency"],
            "sales_channel_id (sample)": tx["sales_channel_id"], "product_group_name (sample)": group,
            "index_group_name (articles)": [a["index_group_name"] for a in arts]}
    rep.table(["Feature", "Count", "Distinct", "Mode", "Mode share", "Top values"],
              [(k, s["count"], s["unique"], s["mode"], f"{100 * s['mode_share']:.1f}%",
                ", ".join(f"{v} ({m:,})" for v, m in s["top"][:3]))
               for k, s in ((k, eda.categorical_summary(v)) for k, v in cats.items())])
    sa = stats["age (customers)"]
    ac = Counter(int(a) // 2 * 2 for a in age[~np.isnan(age)])
    young = max((b for b in ac if b < 35), key=ac.get)
    older = max((b for b in ac if b >= 35), key=ac.get)
    rep.text(f"Prices are scaled by H&M (median {stats['price (sample)']['median']:.4f}); only their *relative* size "
             f"matters. Ages are right-skewed (median {sa['median']:.0f}, mean {sa['mean']:.1f}) and **bimodal**: one "
             f"peak at {young}-{young + 1} and a second at {older}-{older + 1}. Rows per customer are very skewed (skew {stats['rows per customer (sample)']['skew']:.1f}): "
             f"most people buy a few times, a few buy constantly. Online is {100 * online.mean():.0f}% of rows.")

    # ------------------------------------------------------------- 8
    rep.step(8)
    miss = eda.missing_table({**{c: cust[c] for c in cust},
                              "detail_desc (articles)": [a["detail_desc"] for a in arts]})
    full_tx = sum(v["missing"] for v in pt["missing"].values())
    rep.table(["Column", "Missing", "Share"],
              [(k, m, f"{100 * s:.2f}%") for k, m, s in miss]
              + [(f"all 5 transaction columns (full data, {pt['rows']:,} rows)", full_tx, "0.00%")])
    charts.bars([k for k, m, _ in miss if m], [100 * s for _, m, s in miss if m], CH / "phase02_missing.svg",
                "Missing values by column (%)", value_fmt=lambda v: f"{v:.1f}%")
    rep.image("charts/phase02_missing.svg", "missing values")
    fn_blank = np.array([v.strip() == "" for v in cust["FN"]])
    act_blank = np.array([v.strip() == "" for v in cust["Active"]])
    rep.text(f"**FN** and **Active** are blank for about two thirds of customers. They are not *unknown*: the "
             f"columns only ever hold 1.0, so a blank means 'not subscribed' / 'not active' (blank in both together "
             f"for {100 * (fn_blank & act_blank).mean():.1f}% of customers). Phase 3 fills them with 0. "
             "club_member_status, fashion_news_frequency and age are missing for about 1% and get a category or the "
             "median with a flag. The transaction file has **no** blanks, invalid dates or non-numeric prices "
             "(full pass).")

    # ------------------------------------------------------------- 9
    rep.step(9)
    keys = list(zip(tx["t_dat"], tx["customer"], tx["article_id"], tx["price"], tx["sales_channel_id"]))
    dup_sample = len(keys) - len(set(keys))
    rep.table(["Check", "Result", "Meaning"], [
        ("Duplicate customer ids", raw["dup_customer_ids"], "none: one row per customer"),
        ("Duplicate article ids", len(arts) - len(art_by_id), "none: one row per article"),
        ("Identical transaction rows inside the sample", dup_sample, "same day, customer, article, price, channel"),
    ])
    rep.text("Identical transaction lines are **not errors** here: the file has no quantity column, so a customer "
             "who buys two of the same T-shirt appears as two identical rows. Removing them would undercount sales. "
             "Phase 3 therefore *merges* them into one line with quantity = 2 (the full pass finds about 3 million "
             "such rows). Within a 1-in-25 sample most pairs are split apart, so the sample count above is far "
             "smaller than the true number.")

    # ------------------------------------------------------------- 10
    rep.step(10)
    lo, hi, n_out, m = eda.iqr_bounds(price.tolist())
    llo, lhi, ln_out, _ = eda.iqr_bounds(np.log(price).tolist(), k=3.0)
    rep.table(["Rule", "Fence", "Rows outside (sample)", "Share"], [
        ("price, 1.5×IQR", f"{lo:.4f} to {hi:.4f}", n_out, f"{100 * n_out / m:.1f}%"),
        ("log price, 3×IQR, all products together", f"{np.exp(llo):.4f} to {np.exp(lhi):.4f}", ln_out,
         f"{100 * ln_out / m:.2f}%"),
    ])
    fences = prof["transactions"]["price_outlier_fences_by_product_type"]
    pts = Counter(art_by_id.get(a, {}).get("product_type_name", "?") for a in tx["article_id"])
    rows = []
    for t, _ in pts.most_common(6):
        if t in fences:
            p_t = np.array([p for p, a in zip(price, tx["article_id"]) if art_by_id.get(a, {}).get("product_type_name") == t])
            f = fences[t]
            out = int(((p_t < f["low"]) | (p_t > f["high"])).sum())
            rows.append((t, f"{f['low']:.4f} to {f['high']:.4f}", len(p_t), out))
    rep.table(["Product type", "Fence (log price, 3×IQR)", "Sample rows", "Outside"], rows)
    rep.text(f"A plain 1.5×IQR fence flags {100 * n_out / m:.1f}% of prices, but most of those are simply expensive "
             "product types (a coat is not an outlier because it costs more than a sock). The rule used in Phase 3 is "
             "therefore **per product type**, on log price, with a wide 3×IQR fence: it catches only prices that are "
             "impossible for that kind of product (heavy markdowns, data errors). Ages run "
             f"{np.nanmin(age):.0f} to {np.nanmax(age):.0f}, all plausible, so no age is removed.")

    # ------------------------------------------------------------- 11
    rep.step(11)
    week = defaultdict(int)
    week_online = defaultdict(int)
    for d, o in zip(days, online):
        week[int(d // 7)] += every
        week_online[int(d // 7)] += every * int(o)
    wk = sorted(week)[:-1]  # last week is incomplete
    charts.lines({"items sold per week (thousand, estimated from the sample)": [week[w] / 1000 for w in wk]},
                 CH / "phase02_weekly_sales.svg", "Items sold per week", xlabel="week since 2018-09-20",
                 ylabel="thousand items", x_values=wk)
    rep.image("charts/phase02_weekly_sales.svg", "weekly sales")
    month, month_on = Counter(d[:7] for d in tx["t_dat"]), Counter(d[:7] for d, o in zip(tx["t_dat"], online) if o)
    full = sorted(month)[1:-1]  # first and last month are partial
    peaks = [m for m in full if month[m] == max(month[x] for x in full if x[:4] == m[:4])]
    share = {m: month_on[m] / month[m] for m in full}
    top_on = max(share, key=share.get)
    rep.table(["Month (sample × 25)", "Items sold (estimate)", "Online share"],
              [(m, month[m] * every, f"{100 * share[m]:.0f}%") for m in full])
    rep.text(f"Sales peak each year in **{', '.join(peaks)}** (summer collections; busiest single day "
             f"{pt['busiest_day']}). The online share is steady around {100 * np.median(list(share.values())):.0f}% "
             f"except in spring 2020, when stores closed and it reached **{100 * share[top_on]:.0f}% in {top_on}**. "
             "Because behaviour depends on the season, a churn label must compare customers over the **same calendar "
             "window**, which a single cutoff date does.")
    charts.lines({"online share of items (%)": [100 * week_online[w] / week[w] for w in wk]},
                 CH / "phase02_online_share.svg", "Online share per week", xlabel="week since 2018-09-20",
                 ylabel="%", x_values=wk)
    rep.image("charts/phase02_online_share.svg", "online share")
    charts.histogram(age[~np.isnan(age)].tolist(), CH / "phase02_age.svg", "Customer age", bins=40, xlabel="age")
    rep.image("charts/phase02_age.svg", "age histogram")
    g = Counter(group).most_common(10)
    charts.bars([k for k, _ in g], [v * every / 1e6 for _, v in g], CH / "phase02_product_groups.svg",
                "Items sold by product group (million, estimated)", value_fmt=lambda v: f"{v:.1f}")
    rep.image("charts/phase02_product_groups.svg", "product groups")
    charts.histogram(np.log10(list(per_cust.values())).tolist(), CH / "phase02_rows_per_customer.svg",
                     "Sampled rows per customer, log10", bins=30, xlabel="log10 rows", clip_pct=None)
    rep.image("charts/phase02_rows_per_customer.svg", "rows per customer")

    # ------------------------------------------------------------- 12
    rep.step(12)
    enc = {"age": age,
           "FN": np.array([1.0 if v.strip() else 0.0 for v in cust["FN"]]),
           "Active": np.array([1.0 if v.strip() else 0.0 for v in cust["Active"]]),
           "club_active": np.array([1.0 if v == "ACTIVE" else 0.0 for v in cust["club_member_status"]]),
           "news_regularly": np.array([1.0 if v == "Regularly" else 0.0 for v in cust["fashion_news_frequency"]])}
    ok = ~np.isnan(age)
    names, mat = eda.pearson_matrix({k: v[ok].tolist() for k, v in enc.items()})
    charts.heatmap(names, mat, CH / "phase02_correlation_customers.svg", "Correlation between customer columns")
    rep.image("charts/phase02_correlation_customers.svg", "customer correlation")
    pairs = sorted(((names[i], names[j], mat[i, j]) for i in range(len(names)) for j in range(i + 1, len(names))),
                   key=lambda t: -abs(t[2]))[:4]
    rep.table(["Column A", "Column B", "Pearson r"], [(a, b, round(r, 3)) for a, b, r in pairs])
    tcols = {"price": price, "online": online.astype(float), "day_number": days.astype(float),
             "weekday": np.array([(d + 3) % 7 for d in days], dtype=float)}  # 2018-09-20 was a Thursday
    tn, tm = eda.pearson_matrix({k: v.tolist() for k, v in tcols.items()})
    rep.table(["Transaction column A", "Column B", "Pearson r"],
              [(tn[i], tn[j], round(tm[i, j], 3)) for i in range(len(tn)) for j in range(i + 1, len(tn))])
    rep.text(f"**FN, Active and the newsletter flag move together** (r up to {pairs[0][2]:.2f}): they describe one "
             "thing, how engaged the member is with H&M's communication. Phase 4 checks them again at customer level "
             "and drops one if they are redundant. Row-level transaction columns are almost unrelated to each other, "
             "so the useful signals for churn are **per-customer aggregates** (recency, frequency, spend), built in "
             "Phase 4.")
    rep.save("phase02_eda.md")


if __name__ == "__main__":
    main()
