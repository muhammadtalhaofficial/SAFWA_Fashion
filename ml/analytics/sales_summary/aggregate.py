"""Sales analytics — monthly totals + top / least sellers (numpy + stdlib only).

Streams the CLEANED H&M purchase lines (ml/data_cleaning/hm/step2_clean.py: price
outliers removed, repeated rows merged into a quantity column) once, counting units
and revenue per article and per month, then joins article names from the cleaned
articles file.
Aggregation, not a model — exact counts are the honest answer to "what sold most
/ least" and "sale of the month".

Run:
  backend/.venv/Scripts/python.exe ml/analytics/sales_summary/aggregate.py
"""

from __future__ import annotations

import csv
import json
import os
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
os.chdir(ROOT)

CLEAN = ROOT / "ml/datasets/cleaned/hm"
TX_CANDIDATES = [CLEAN / "hm_transactions_clean.csv"]
ARTICLES_CANDIDATES = [CLEAN / "hm_articles_clean.csv"]
ARTIFACTS = ROOT / "ml" / "analytics" / "sales_summary" / "artifacts"
TOP_N = 12


def _first(paths):
    return next((p for p in paths if p.exists()), None)


def load_article_names() -> dict:
    path = _first(ARTICLES_CANDIDATES)
    names = {}
    if path is None:
        return names
    with open(path, "r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            names[row["article_id"]] = {
                "name": row.get("prod_name", ""),
                "type": row.get("product_type_name", ""),
                "group": row.get("product_group_name", ""),
            }
    return names


def main():
    tx = _first(TX_CANDIDATES)
    if tx is None:
        raise SystemExit("hm_transactions_clean.csv not found: run ml/data_cleaning/hm/step2_clean.py first.")
    print("Loading article names...")
    names = load_article_names()
    print(f"{len(names):,} articles")

    units = defaultdict(int)
    revenue = defaultdict(float)
    month_units = defaultdict(int)
    month_rev = defaultdict(float)

    print(f"Streaming {tx.name} (a few minutes)...")
    with open(tx, "r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        header = next(r)
        i_dat, i_art = header.index("t_dat"), header.index("article_id")
        i_price, i_qty = header.index("price"), header.index("quantity")
        rows = 0
        for row in r:
            rows += 1
            a = row[i_art]
            q = int(row[i_qty])
            v = float(row[i_price]) * q  # price is per unit
            units[a] += q
            revenue[a] += v
            ym = row[i_dat][:7]  # YYYY-MM
            month_units[ym] += q
            month_rev[ym] += v
            if rows % 5_000_000 == 0:
                print(f"  ...{rows:,} rows")
    print(f"Done: {rows:,} purchase lines · {len(units):,} distinct articles sold")

    def decorate(a):
        info = names.get(a, {})
        return {
            "article_id": a,
            "name": info.get("name") or f"Article {a}",
            "type": info.get("type", ""),
            "units": units[a],
            "revenue": round(revenue[a], 2),
        }

    ranked = sorted(units.keys(), key=lambda a: units[a], reverse=True)
    top = [decorate(a) for a in ranked[:TOP_N]]
    # Least sold among articles that sold at least once.
    least = [decorate(a) for a in ranked[-TOP_N:][::-1]]

    months = sorted(month_units.keys())
    monthly = [
        {"month": m, "units": month_units[m], "revenue": round(month_rev[m], 2)}
        for m in months
    ]
    # "Sale of the month" — the single best month by revenue.
    best_month = max(monthly, key=lambda m: m["revenue"]) if monthly else None

    # Top product TYPES (category-level), most and least by units.
    type_units = defaultdict(int)
    for a, u in units.items():
        t = names.get(a, {}).get("type") or "Unknown"
        type_units[t] += u
    types_ranked = sorted(type_units.items(), key=lambda kv: kv[1], reverse=True)
    top_types = [{"type": t, "units": u} for t, u in types_ranked[:TOP_N]]

    blob = {
        "task": "sales analytics (monthly + top/least sellers)",
        "dataset": "H&M Personalized Fashion Recommendations (Kaggle), cleaned",
        "cleaned": True,
        "total_transactions": sum(units.values()),
        "purchase_lines": rows,
        "distinct_articles_sold": len(units),
        "monthly": monthly,
        "best_month": best_month,
        "top_sellers": top,
        "least_sellers": least,
        "top_types": top_types,
        "generated_at": date.today().isoformat(),
    }
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS / "sales.json").write_text(json.dumps(blob, indent=2), encoding="utf-8")
    print(f"Saved: {ARTIFACTS / 'sales.json'}")
    print("Best month by revenue:", best_month)
    print("Top seller:", top[0] if top else None)


if __name__ == "__main__":
    main()
