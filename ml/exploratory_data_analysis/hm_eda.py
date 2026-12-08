"""Exploratory data analysis of the CLEAN H&M data.

Reads the outputs of ml/data_cleaning/hm/step2_clean.py and writes
  ml/exploratory_data_analysis/reports/HM_EDA.md      the findings
  ml/exploratory_data_analysis/charts/*.svg           one chart per question

Each section answers one question about the data and ends with what it means
for the models we train next (demand forecasting, segmentation,
recommendations, churn). Charts are plain SVG drawn here (no matplotlib:
Windows Application Control blocks it on this machine).

Run (after the preprocessing steps):
  backend/.venv/Scripts/python.exe ml/exploratory_data_analysis/hm_eda.py
"""

from __future__ import annotations

import csv
import math
import os
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
CLEAN = ROOT / "ml" / "datasets" / "cleaned" / "hm"
OUT = ROOT / "ml" / "exploratory_data_analysis"
CHARTS = OUT / "charts"
REPORT = OUT / "reports" / "HM_EDA.md"
INK, GREY, LIGHT = "#1a1714", "#737373", "#e5e5e5"


def rows(name: str):
    path = CLEAN / name
    if not path.exists():
        sys.exit(f"{path.relative_to(ROOT)} missing: run ml/data_cleaning/hm/step2_clean.py first.")
    with path.open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


# ------------------------------------------------------------------ SVG charts


def _frame(title: str, w: int, h: int, body: str) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="Helvetica, Arial, sans-serif">'
            f'<rect width="{w}" height="{h}" fill="#fff"/>'
            f'<text x="16" y="26" font-size="15" font-weight="600" fill="{INK}">{title}</text>{body}</svg>')


def _fmt(v: float) -> str:
    if abs(v) >= 1e6:
        return f"{v / 1e6:.1f}M"
    if abs(v) >= 1e3:
        return f"{v / 1e3:.0f}k" if abs(v) >= 1e4 else f"{v / 1e3:.1f}k"
    return f"{v:.3g}"


def line_chart(name: str, title: str, labels: list[str], values: list[float], every: int = 8) -> str:
    w, h, l, r, t, b = 900, 340, 60, 20, 44, 40
    vmax = max(values) * 1.1
    x = lambda i: l + i * (w - l - r) / max(1, len(values) - 1)
    y = lambda v: t + (1 - v / vmax) * (h - t - b)
    body = ""
    for k in range(5):
        v = vmax * k / 4
        body += (f'<line x1="{l}" x2="{w - r}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{LIGHT}"/>'
                 f'<text x="{l - 6}" y="{y(v) + 4:.1f}" font-size="11" text-anchor="end" fill="{GREY}">{_fmt(v)}</text>')
    pts = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(values))
    body += f'<polyline points="{pts}" fill="none" stroke="{INK}" stroke-width="2"/>'
    for i, lab in enumerate(labels):
        if i % every == 0:
            body += f'<text x="{x(i):.1f}" y="{h - 14}" font-size="10" text-anchor="middle" fill="{GREY}">{lab}</text>'
    return _save(name, _frame(title, w, h, body))


def hbar_chart(name: str, title: str, items: list[tuple[str, float]], value_fmt=_fmt) -> str:
    w, l, r, t, row = 900, 190, 80, 44, 24
    h = t + row * len(items) + 16
    vmax = max(v for _, v in items) or 1
    body = ""
    for i, (lab, v) in enumerate(items):
        yy = t + i * row
        bw = (w - l - r) * v / vmax
        body += (f'<text x="{l - 8}" y="{yy + 15}" font-size="12" text-anchor="end" fill="{INK}">{lab}</text>'
                 f'<rect x="{l}" y="{yy + 3}" width="{bw:.1f}" height="{row - 8}" fill="{INK}"/>'
                 f'<text x="{l + bw + 6:.1f}" y="{yy + 15}" font-size="11" fill="{GREY}">{value_fmt(v)}</text>')
    return _save(name, _frame(title, w, h, body))


def vbar_chart(name: str, title: str, items: list[tuple[str, float]]) -> str:
    w, h, l, r, t, b = 900, 320, 60, 20, 44, 46
    vmax = max(v for _, v in items) * 1.1 or 1
    bw = (w - l - r) / len(items)
    body = ""
    for k in range(5):
        v = vmax * k / 4
        yy = t + (1 - v / vmax) * (h - t - b)
        body += (f'<line x1="{l}" x2="{w - r}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="{LIGHT}"/>'
                 f'<text x="{l - 6}" y="{yy + 4:.1f}" font-size="11" text-anchor="end" fill="{GREY}">{_fmt(v)}</text>')
    for i, (lab, v) in enumerate(items):
        bh = (h - t - b) * v / vmax
        xx = l + i * bw
        body += (f'<rect x="{xx + 2:.1f}" y="{h - b - bh:.1f}" width="{bw - 4:.1f}" height="{bh:.1f}" fill="{INK}"/>'
                 f'<text x="{xx + bw / 2:.1f}" y="{h - b + 16}" font-size="10" text-anchor="middle" '
                 f'fill="{GREY}">{lab}</text>')
    return _save(name, _frame(title, w, h, body))


def _save(name: str, svg: str) -> str:
    CHARTS.mkdir(parents=True, exist_ok=True)
    (CHARTS / name).write_text(svg, encoding="utf-8")
    return f"../charts/{name}"


# ------------------------------------------------------------------ analysis


def main() -> None:
    md: list[str] = []

    def section(title: str, chart: str | None, seen: list[str], means: list[str]) -> None:
        md.extend([f"## {title}", ""])
        if chart:
            md.extend([f"![{title}]({chart})", ""])
        md.append("**What we see**")
        md.extend(f"- {s}" for s in seen)
        md.extend(["", "**What it means for the models**"])
        md.extend(f"- {s}" for s in means)
        md.append("")

    # 1 · Weekly sales over time -------------------------------------------------
    weekly = [r for r in rows("hm_weekly_total.csv")]
    full = [r for r in weekly if int(r["days_in_data"]) == 7]
    units = [int(r["units"]) for r in full]
    labels = [r["week_start"][2:7] for r in full]
    ch = line_chart("01_weekly_units.svg", "Units sold per week (full weeks only)", labels, units)
    peak = max(full, key=lambda r: int(r["units"]))
    low = min(full, key=lambda r: int(r["units"]))
    by_year = defaultdict(list)
    for r in full:
        by_year[r["week_start"][:4]].append(int(r["units"]))
    a = np.array(units, float)
    lag1 = float(np.corrcoef(a[:-1], a[1:])[0, 1])
    lag52 = float(np.corrcoef(a[:-52], a[52:])[0, 1]) if len(a) > 60 else float("nan")
    section("1. How do sales move week by week?", ch, [
        f"{len(full)} full weeks from {full[0]['week_start']} to {full[-1]['week_start']}; the first and last "
        "weeks are partial and are left out of modelling.",
        f"Average {a.mean():,.0f} units a week (std {a.std():,.0f}). Peak week {peak['week_start']} "
        f"({int(peak['units']):,} units), lowest {low['week_start']} ({int(low['units']):,}).",
        "Average per year: " + ", ".join(f"{y} {np.mean(v):,.0f}" for y, v in sorted(by_year.items())) + ".",
        f"Correlation with the previous week: {lag1:.2f}; with the same week a year earlier: {lag52:.2f}.",
    ], [
        f"Last week's sales {'strongly' if lag1 >= 0.6 else 'partly'} predict this week's (r = {lag1:.2f}), so "
        "lag features (1, 2 and 4 weeks) belong in the demand model.",
        (f"The same-week-last-year correlation (r = {lag52:.2f}) points to yearly seasonality: add week-of-year "
         "(sin and cos) or a 52-week lag." if lag52 >= 0.3 else
         f"The same-week-last-year correlation is weak (r = {lag52:.2f}), so seasonality adds little; test it "
         "rather than assume it."),
        "Evaluate on later weeks only (time-ordered split, no shuffling): a shuffled split would let the model "
        "see the future.",
    ])

    # 2 · Categories and segments ------------------------------------------------
    cat_units, seg_units = Counter(), Counter()
    for r in rows("hm_weekly_category.csv"):
        cat_units[r["store_category"]] += int(r["units"])
        seg_units[r["segment"]] += int(r["units"])
    total = sum(cat_units.values())
    ch = hbar_chart("02_units_by_category.svg", "Units sold by store category", cat_units.most_common(),
                    lambda v: f"{_fmt(v)} ({100 * v / total:.1f}%)")
    top3 = cat_units.most_common(3)
    section("2. Which categories sell?", ch, [
        "Top categories: " + ", ".join(f"{c} {100 * v / total:.1f}%" for c, v in top3) + ".",
        "By customer segment: " + ", ".join(f"{s} {100 * v / total:.1f}%" for s, v in seg_units.most_common()) + ".",
        f"Categories outside the store's range (underwear, swimwear, other): "
        f"{100 * sum(v for c, v in cat_units.items() if c in ('Underwear & Nightwear', 'Swimwear', 'Other')) / total:.1f}% "
        "of units.",
    ], [
        "Sales are uneven across categories, so per-category forecasts are more useful for stock decisions "
        "than one store total.",
        "Small categories have noisy weekly series: forecast them with shared features (one model across "
        "categories) rather than a separate model each.",
    ])

    # 3 · Customers: age and activity -------------------------------------------
    ages = np.array([int(r["age"]) for r in rows("hm_customers_clean.csv")])
    bins = [16, 20, 25, 30, 35, 40, 45, 50, 55, 60, 70, 100]
    hist = np.histogram(ages, bins=bins)[0]
    # peaks: ages whose 1-year count (smoothed over 5 years) is the highest within 8 years either side
    yc = np.bincount(ages, minlength=100)[16:100].astype(float)
    sm = np.convolve(yc, np.ones(5) / 5, mode="same")
    age_peaks = [16 + i for i in range(len(sm))
                 if sm[i] == sm[max(0, i - 8): i + 9].max() and sm[i] > 0.25 * sm.max()]
    ch = vbar_chart("03_customer_age.svg", "Customers by age",
                    [(f"{bins[i]}-{bins[i + 1] - 1}", float(hist[i])) for i in range(len(hist))])
    section("3. Who are the customers?", ch, [
        f"{len(ages):,} customers; median age {np.median(ages):.0f}, mean {ages.mean():.1f}.",
        f"{100 * ((ages >= 20) & (ages < 30)).mean():.1f}% are in their twenties; "
        f"{100 * (ages >= 50).mean():.1f}% are 50 or older.",
        f"The age distribution has {len(age_peaks)} peak{'s' if len(age_peaks) != 1 else ''} (around "
        + " and ".join(str(a) for a in age_peaks) + ").",
    ], [
        ("Age is a useful segmentation feature, but several peaks mean a single average would describe nobody: "
         "K-Means on age plus purchase behaviour should separate these groups." if len(age_peaks) > 1 else
         "Age is a useful segmentation feature alongside purchase behaviour."),
        "Scale age before K-Means so it does not dominate spend and frequency.",
    ])

    act = list(rows("hm_customer_activity.csv"))
    end = max(date.fromisoformat(r["last_purchase"]) for r in act)
    visits = np.array([int(r["visits"]) for r in act])
    spend = np.array([float(r["spend"]) for r in act])
    recency = np.array([(end - date.fromisoformat(r["last_purchase"])).days for r in act])
    vb = [(1, 1), (2, 2), (3, 5), (6, 10), (11, 20), (21, 50), (51, 10_000)]
    ch = vbar_chart("04_visits_per_customer.svg", "Customers by number of shopping days",
                    [(f"{lo}" if lo == hi else (f"{lo}-{hi}" if hi < 10_000 else f"{lo}+"),
                      float(((visits >= lo) & (visits <= hi)).sum())) for lo, hi in vb])
    once = (visits == 1).mean()
    top10 = np.sort(spend)[::-1]
    share_top10 = top10[: len(top10) // 10].sum() / top10.sum()
    section("4. How often do customers come back?", ch, [
        f"{100 * once:.1f}% of buying customers shopped on only one day; the median customer shopped on "
        f"{np.median(visits):.0f} day{'s' if np.median(visits) != 1 else ''}.",
        f"The top 10% of customers account for {100 * share_top10:.1f}% of spend.",
        f"Median days since last purchase: {np.median(recency):.0f} (measured at {end.isoformat()}).",
    ], [
        "Recency, frequency and spend are very skewed: log-transform them before K-Means, otherwise a few heavy "
        "buyers decide the clusters.",
        "Many one-time buyers make churn prediction worthwhile, and recommendations must work for "
        "customers with little history (fall back to popular items).",
    ])

    rb = [0, 7, 30, 90, 180, 365, 10_000]
    ch = vbar_chart("05_days_since_last_purchase.svg", "Customers by days since last purchase",
                    [(f"{rb[i]}-{rb[i + 1] - 1}" if rb[i + 1] < 10_000 else f"{rb[i]}+",
                      float(((recency >= rb[i]) & (recency < rb[i + 1])).sum())) for i in range(len(rb) - 1)])
    section("5. How recently did customers buy?", ch, [
        f"{100 * (recency < 30).mean():.1f}% bought in the last 30 days; "
        f"{100 * (recency >= 180).mean():.1f}% have not bought for 6 months or more.",
    ], [
        "A clear split between active and lapsed customers: a good target for a churn model "
        "(will this customer buy in the next 4 weeks?).",
    ])

    # 6 · Product concentration --------------------------------------------------
    art_units = np.sort(np.array([int(r["units"]) for r in rows("hm_article_sales.csv")]))[::-1]
    cum = np.cumsum(art_units) / art_units.sum()
    pts = [(f"{p}%", float(100 * cum[max(0, int(len(cum) * p / 100) - 1)])) for p in (1, 5, 10, 20, 30, 50, 100)]
    ch = vbar_chart("06_article_concentration.svg", "Share of units sold by the top X% of articles", pts)
    section("6. Do a few products sell most?", ch, [
        f"{len(art_units):,} articles sold at least once.",
        f"The top 1% of articles sell {pts[0][1]:.1f}% of units, the top 10% sell {pts[2][1]:.1f}%, "
        f"the top 20% sell {pts[3][1]:.1f}%.",
        f"Median article: {np.median(art_units):.0f} units over two years.",
    ], [
        "A 'recommend the best sellers' baseline will be strong; any recommendation model must beat it to be "
        "worth using.",
        "The long tail of rarely sold articles has too little data for item-to-item learning alone; recent "
        "popularity is the fallback.",
    ])

    # 7 · Prices and channels (scan the clean transactions once) ---------------
    print("Scanning hm_transactions_clean.csv for prices, weekdays and baskets …")
    price_hist = np.zeros(40)
    edges = np.linspace(math.log10(0.001), math.log10(0.6), 41)
    weekday = Counter()
    online_units = units_all = 0
    basket = Counter()
    cur = None
    size = 0
    with (CLEAN / "hm_transactions_clean.csv").open(encoding="utf-8") as f:
        next(f)
        for k, line in enumerate(f):
            d, _, ci, _, p, chn, q = line.rstrip("\n").split(",")
            q = int(q)
            units_all += q
            if chn == "2":
                online_units += q
            if k % 5 == 0:
                lp = math.log10(float(p))
                i = int(np.searchsorted(edges, lp)) - 1
                if 0 <= i < 40:
                    price_hist[i] += 1
            key = (d, ci)
            if key != cur:
                if cur is not None:
                    basket[min(size, 15)] += 1
                    weekday[date.fromisoformat(cur[0]).weekday()] += 1
                cur, size = key, 0
            size += q
    basket[min(size, 15)] += 1
    mids = 10 ** ((edges[:-1] + edges[1:]) / 2)
    ch = vbar_chart("07_price_distribution.svg", "Line items by price (log scale, H&M scaled price)",
                    [(f"{m:.3f}" if i % 5 == 0 else "", float(price_hist[i])) for i, m in enumerate(mids)])
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    ch2 = vbar_chart("08_baskets_by_weekday.svg", "Shopping baskets by weekday", [(days[i], float(weekday[i])) for i in range(7)])
    total_baskets = sum(basket.values())
    mean_basket = sum(s * c for s, c in basket.items()) / total_baskets
    md.extend(["## 7. Prices, weekdays and baskets", "", f"![Price distribution]({ch})", "",
               f"![Baskets by weekday]({ch2})", ""])
    md.append("**What we see**")
    md.extend(f"- {s}" for s in [
        "Prices are spread over two orders of magnitude, so a log scale is needed to see the shape.",
        f"{100 * online_units / units_all:.1f}% of units were sold online (channel 2), the rest in store.",
        f"{total_baskets:,} baskets (one customer on one day); {mean_basket:.2f} units per basket on average; "
        f"{100 * basket[1] / total_baskets:.1f}% of baskets hold a single unit.",
        "Busiest weekday: " + days[max(weekday, key=weekday.get)] + "; quietest: " + days[min(weekday, key=weekday.get)] + ".",
    ])
    md.extend(["", "**What it means for the models**"])
    md.extend(f"- {s}" for s in [
        "Use log(price) as a feature; raw price would be dominated by a few expensive items.",
        "Multi-item baskets are what item-to-item recommendations learn from ('bought together').",
        "Weekly totals hide the weekday pattern, which is fine for weekly forecasting.",
    ])
    md.append("")

    header = [
        "# H&M exploratory data analysis (clean data)",
        "",
        f"Generated {date.today().isoformat()} by `ml/exploratory_data_analysis/hm_eda.py` from the clean files of "
        "`ml/data_cleaning/hm/step2_clean.py`. Cleaning itself is documented in "
        "`ml/data_cleaning/hm/reports/HM_BEFORE_AFTER.md`.",
        "",
        "Charts are in `ml/exploratory_data_analysis/charts/`.",
        "",
    ]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(header + md), encoding="utf-8")
    print(f"Wrote {REPORT} and {len(list(CHARTS.glob('*.svg')))} charts.")


if __name__ == "__main__":
    main()
