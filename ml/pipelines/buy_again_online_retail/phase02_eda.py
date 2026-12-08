"""Online Retail II · Phase 2: Exploratory Data Analysis (steps 6 to 12).

  6  Dataset Overview          first rows, what one row is
  7  Statistical Analysis      mean, median, mode, std, quartiles, skew
  8  Missing Value Analysis    which columns have blanks and whether that matters
  9  Duplicate Detection       lines entered twice
 10  Outlier Detection         IQR fences, impossible values, non-product lines
 11  Data Visualization        revenue over time, countries, basket values, hours
 12  Correlation Analysis      how the numeric columns move together

Nothing is changed here; findings feed the cleaning rules of Phase 3.
Output: reports/phase02_eda.md, charts/phase02_*.svg
Run: backend/.venv/Scripts/python.exe -I ml/pipelines/buy_again_online_retail/phase02_eda.py
"""

from __future__ import annotations

import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from pipelines.common import store  # noqa: E402

store.setup()
import numpy as np  # noqa: E402

from pipelines.common import charts, eda  # noqa: E402
from pipelines.common.report import PhaseReport  # noqa: E402

CH = HERE / "charts"
EXCEL_EPOCH = datetime(1899, 12, 30)
NON_PRODUCT = {"POST", "DOT", "C2", "C3", "M", "m", "D", "S", "BANK CHARGES", "AMAZONFEE", "CRUK", "ADJUST",
               "ADJUST2", "B", "TEST001", "TEST002", "GIFT"}
VOUCHER = re.compile(r"^gift_\d+_\d+$")


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def main() -> None:
    c = store.load(HERE, "raw")
    n = len(c["Invoice"])
    rep = PhaseReport(HERE, 2, "Online Retail II customer repeat purchase", "phase02_eda.py")
    q = np.array([num(v) if num(v) is not None else np.nan for v in c["Quantity"]])
    p = np.array([num(v) if num(v) is not None else np.nan for v in c["Price"]])
    val = q * p
    days = np.array([num(v) if num(v) is not None else np.nan for v in c["InvoiceDate"]])
    dt = [EXCEL_EPOCH + timedelta(days=float(d)) if d == d else None for d in days]
    cancel = np.array([str(i).upper().startswith("C") for i in c["Invoice"]])
    guest = np.array([str(x).strip() == "" for x in c["Customer ID"]])

    rep.step(6)
    rep.text(f"{n:,} rows; **one row is one product line on one invoice**. A customer's purchase (basket) is all "
             "lines sharing an invoice number.")
    rep.table(["Invoice", "StockCode", "Description", "Quantity", "Date", "Price", "Customer ID", "Country"],
              [(c["Invoice"][i], c["StockCode"][i], c["Description"][i][:30], c["Quantity"][i],
                dt[i].strftime("%Y-%m-%d %H:%M") if dt[i] else "", c["Price"][i], c["Customer ID"][i], c["Country"][i])
               for i in range(5)])
    rep.kv([("Invoices", len(set(c["Invoice"]))), ("Products (stock codes)", len(set(c["StockCode"]))),
            ("Customers", len(set(c["Customer ID"])) - 1), ("Countries", len(set(c["Country"]))),
            ("Date range", f"{min(d for d in dt if d):%Y-%m-%d} to {max(d for d in dt if d):%Y-%m-%d}")])

    rep.step(7)
    stats = {"Quantity": eda.numeric_summary(q[~np.isnan(q)].tolist()),
             "Price (£)": eda.numeric_summary(p[~np.isnan(p)].tolist()),
             "Line value (£)": eda.numeric_summary(val[~np.isnan(val)].tolist())}
    rep.table(["Feature", "Count", "Mean", "Median", "Mode", "Std", "Min", "Q1", "Q3", "Max", "Skew"],
              [(k, s["count"], s["mean"], s["median"], s["mode"], s["std"], s["min"], s["q1"], s["q3"], s["max"], s["skew"])
               for k, s in stats.items()])
    cats = {k: eda.categorical_summary(c[k]) for k in ("Country", "StockCode", "Description")}
    rep.table(["Feature", "Count", "Distinct", "Mode", "Mode share", "Top values"],
              [(k, s["count"], s["unique"], s["mode"], f"{100 * s['mode_share']:.1f}%",
                ", ".join(f"{v} ({m:,})" for v, m in s["top"][:3])) for k, s in cats.items()])
    rep.text(f"The typical line is small (median {stats['Quantity']['median']:.0f} units at "
             f"£{stats['Price (£)']['median']:.2f}), but the extremes are huge in both directions (skew "
             f"{stats['Quantity']['skew']:.0f}): bulk orders, cancellations with negative quantities and "
             "accounting adjustments. The UK dominates the country column.")

    rep.step(8)
    miss = eda.missing_table({k: c[k] for k in c})
    rep.table(["Column", "Missing", "Share"], [(k, m, f"{100 * s:.2f}%") for k, m, s in miss])
    charts.bars([k for k, m, _ in miss if m], [100 * s for _, m, s in miss if m], CH / "phase02_missing.svg",
                "Missing values by column (%)", value_fmt=lambda v: f"{v:.2f}%")
    rep.image("charts/phase02_missing.svg", "missing values")
    gv = np.nansum(val[guest])
    rep.text(f"**Customer ID** is blank on {100 * guest.mean():.1f}% of lines ({100 * gv / np.nansum(val):.1f}% of "
             "the money). These are guest checkouts: they are real sales, but they cannot be linked to a person, so "
             "they cannot be used to learn *customer* behaviour. **Description** is blank on a few thousand lines, "
             "almost all of them zero-price adjustments.")

    rep.step(9)
    keys = list(zip(*(c[k] for k in c)))
    exact = n - len(set(keys))
    rep.table(["Check", "Rows", "Meaning"], [
        ("Exact duplicate lines (all 8 columns equal)", exact, "the same line stored twice"),
        ("Invoices with more than one line", sum(1 for v in Counter(c["Invoice"]).values() if v > 1),
         "normal: a basket has many products"),
    ])
    rep.text(f"{exact:,} lines ({100 * exact / n:.1f}%) are exact copies (same invoice, product, quantity, time, "
             "price and customer). They would double-count sales and are removed in Phase 3.")

    rep.step(10)
    rows = []
    for name, arr in [("Quantity", q), ("Price", p), ("Line value", val)]:
        lo, hi, n_out, m = eda.iqr_bounds(arr[~np.isnan(arr)].tolist())
        rows.append((name, f"{lo:.2f} to {hi:.2f}", n_out, f"{100 * n_out / m:.1f}%"))
    rep.table(["Feature", "IQR fence (1.5×)", "Outside fence", "Share"], rows)
    non_prod = Counter(code for code in c["StockCode"] if code in NON_PRODUCT or VOUCHER.match(code))
    rep.table(["Unusual values", "Lines", "What they are"], [
        ("Quantity ≤ 0", int((q <= 0).sum()), "cancellations (invoice 'C…') and stock write-offs"),
        ("of which on non-cancelled invoices", int(((q <= 0) & ~cancel).sum()), "write-offs: not sales"),
        ("Price ≤ 0", int((p <= 0).sum()), "free samples, write-offs, bad-debt adjustments"),
        ("Non-product stock codes", sum(non_prod.values()), ", ".join(f"{k} {v:,}" for k, v in non_prod.most_common(6))),
        ("Cancellation lines", int(cancel.sum()), "returns: real, kept as negative quantities"),
    ])
    big = np.argsort(-np.nan_to_num(np.abs(q)))[:5]
    rep.table(["Largest |quantity|", "Invoice", "Product", "Price"],
              [(int(q[i]), c["Invoice"][i], c["Description"][i][:35], c["Price"][i]) for i in big])
    rep.text(f"The fences flag {rows[0][3]} of quantities and {rows[1][3]} of prices because the distributions are "
             "so skewed; most of those are genuine wholesale orders and stay. Lines that are **not sales** (postage, fees, write-offs, "
             "price ≤ 0) are removed in Phase 3. The giant orders (80,995 units) were cancelled the same day, so "
             "they cancel out once returns are netted per customer.")

    rep.step(11)
    month_val = defaultdict(float)
    hour, wday = Counter(), Counter()
    for d, v, cn in zip(dt, val, cancel):
        if d is None or v != v:
            continue
        month_val[d.strftime("%Y-%m")] += v
        if not cn:
            hour[d.hour] += 1
            wday[d.strftime("%a")] += 1
    months = sorted(month_val)
    charts.lines({"net revenue (£k)": [month_val[m] / 1000 for m in months]}, CH / "phase02_monthly_revenue.svg",
                 "Net revenue per month", xlabel="month", ylabel="£ thousand", x_values=months)
    rep.image("charts/phase02_monthly_revenue.svg", "monthly revenue")
    rep.text("Strong seasonality: revenue climbs every autumn to a November peak (Christmas gift buying) and falls "
             "in December–January. A model of 'will this customer come back in the next 90 days' must therefore use "
             "the **same calendar window** for every customer, which the single cutoff date of Phase 4 does.")
    ctry = Counter()
    for co, v in zip(c["Country"], val):
        if v == v:
            ctry[co] += v
    top = ctry.most_common(10)
    charts.bars([k for k, _ in top], [v / 1000 for _, v in top], CH / "phase02_countries.svg",
                "Net revenue by country, top 10 (£ thousand)", value_fmt=lambda v: f"{v:,.0f}")
    rep.image("charts/phase02_countries.svg", "countries")
    pos = val[(val > 0) & ~np.isnan(val)]
    charts.histogram(np.log10(pos).tolist(), CH / "phase02_line_value_log.svg", "Line value, log10(£)",
                     xlabel="log10 line value", clip_pct=None)
    rep.image("charts/phase02_line_value_log.svg", "line values")
    hours = sorted(hour)
    charts.bars([f"{h}:00" for h in hours], [hour[h] for h in hours], CH / "phase02_hours.svg",
                "Invoice lines by hour of day", horizontal=False)
    rep.image("charts/phase02_hours.svg", "hours")
    order = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    rep.table(["Weekday"] + order, [("Lines", *[wday.get(d, 0) for d in order])])
    rep.text("Trading happens in office hours and almost never on Saturdays: many customers are small businesses "
             "(gift shops) buying wholesale, which is why frequency and basket size vary so much between customers.")

    rep.step(12)
    ok = ~np.isnan(q) & ~np.isnan(p) & ~np.isnan(days)
    hr = np.array([d.hour if d else np.nan for d in dt])
    cols = {"quantity": q[ok], "price": p[ok], "line_value": val[ok], "hour": hr[ok], "day_number": days[ok],
            "is_cancellation": cancel[ok].astype(float), "is_guest": guest[ok].astype(float)}
    names, mat = eda.pearson_matrix({k: v.tolist() for k, v in cols.items()})
    charts.heatmap(names, mat, CH / "phase02_correlation.svg", "Pearson correlation between line-level columns")
    rep.image("charts/phase02_correlation.svg", "correlation")
    pairs = sorted(((names[i], names[j], mat[i, j]) for i in range(len(names)) for j in range(i + 1, len(names))),
                   key=lambda t: -abs(t[2]))[:6]
    rep.table(["Column A", "Column B", "Pearson r"], [(a, b, round(r, 3)) for a, b, r in pairs])
    qp = mat[names.index("quantity"), names.index("price")]
    rep.text(f"Apart from line value (which is quantity × price), line-level columns are only weakly related; "
             f"quantity and price have r = {qp:.3f}, because a few extreme lines dominate Pearson's r on raw values. "
             "Correlation that matters for the task is between **customer-level** "
             "features (how often, how recently, how much), which only exist after aggregation; Phase 4 builds them "
             "and checks their correlation again before choosing features.")

    rep.save("phase02_eda.md")


if __name__ == "__main__":
    main()
