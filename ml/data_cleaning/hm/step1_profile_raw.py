"""STEP 1 · Profile the RAW H&M data ("BEFORE cleaning").

Reads the three raw Kaggle files exactly as downloaded and records, for each one:
row and column counts, missing values per column, duplicates, invalid values,
inconsistent labels, numeric ranges and outliers, and referential integrity
(do transactions point at articles / customers that exist?).

Nothing is changed here. The output is the "before" half of the
BEFORE vs AFTER report:
  ml/data_cleaning/hm/reports/hm_01_raw_profile.json

Run:
  backend/.venv/Scripts/python.exe ml/data_cleaning/hm/step1_profile_raw.py
"""

from __future__ import annotations

import time
from collections import Counter, defaultdict
from datetime import date

import numpy as np

from hm_common import (
    RAW_ARTICLES, RAW_CUSTOMERS, RAW_PROFILE_JSON, RAW_TRANSACTIONS, Progress,
    describe, parse_date, raw_file, read_csv, store_category, write_json,
)

PRICE_SAMPLE_EVERY = 10  # keep every 10th price for quantiles (exact min/max/mean on all rows)


def missing_counts(rows_missing: Counter, n: int, columns: list[str]) -> dict:
    return {c: {"missing": rows_missing[c], "pct": round(100 * rows_missing[c] / n, 3) if n else 0} for c in columns}


def profile_articles() -> tuple[dict, dict[str, str]]:
    path = raw_file(RAW_ARTICLES)
    print(f"Profiling {path.name} …")
    rows = list(read_csv(path))
    cols = list(rows[0].keys())
    miss = Counter()
    for r in rows:
        for c in cols:
            if r[c] is None or r[c].strip() == "":
                miss[c] += 1
    ids = Counter(r["article_id"] for r in rows)
    placeholder = Counter()
    for r in rows:
        for c in ("product_type_name", "colour_group_name", "graphical_appearance_name",
                  "perceived_colour_value_name", "garment_group_name", "product_group_name"):
            if r[c] in ("Unknown", "undefined", "-1", "Undefined"):
                placeholder[c] += 1
    cats = Counter(store_category(r["product_group_name"], r["product_type_name"],
                                  r["garment_group_name"], r["index_group_name"]) for r in rows)
    group_of = {r["article_id"]: r["product_type_name"] for r in rows}  # outlier fences per product type
    redundant = [c for c in cols if c.endswith(("_no", "_id", "_code")) and c not in ("article_id", "product_code")]
    prof = {
        "file": path.name,
        "rows": len(rows),
        "columns": len(cols),
        "column_names": cols,
        "missing": missing_counts(miss, len(rows), cols),
        "duplicate_article_ids": sum(v - 1 for v in ids.values() if v > 1),
        "unique_products (product_code)": len({r["product_code"] for r in rows}),
        "placeholder_labels": dict(placeholder),
        "redundant_code_columns": redundant,
        "index_group": dict(Counter(r["index_group_name"] for r in rows)),
        "product_group": dict(Counter(r["product_group_name"] for r in rows).most_common()),
        "store_category_if_mapped": dict(cats.most_common()),
    }
    return prof, group_of


def profile_customers() -> tuple[dict, set[str]]:
    path = raw_file(RAW_CUSTOMERS)
    print(f"Profiling {path.name} …")
    n = 0
    miss = Counter()
    cols: list[str] = []
    ages, ids = [], set()
    dup_ids = 0
    values = defaultdict(Counter)
    bad_age = 0
    for r in read_csv(path):
        if not cols:
            cols = list(r.keys())
        n += 1
        cid = r["customer_id"]
        if cid in ids:
            dup_ids += 1
        ids.add(cid)
        for c in cols:
            if r[c] is None or r[c].strip() == "":
                miss[c] += 1
        for c in ("FN", "Active", "club_member_status", "fashion_news_frequency"):
            values[c][r[c] or "<missing>"] += 1
        if r["age"]:
            a = float(r["age"])
            ages.append(a)
            if a < 16 or a > 99:
                bad_age += 1
    prof = {
        "file": path.name,
        "rows": n,
        "columns": len(cols),
        "column_names": cols,
        "missing": missing_counts(miss, n, cols),
        "duplicate_customer_ids": dup_ids,
        "value_counts": {c: dict(v) for c, v in values.items()},
        "inconsistent_labels": {
            "fashion_news_frequency": "'None' and 'NONE' both mean no newsletter"
            if {"None", "NONE"} <= set(values["fashion_news_frequency"]) else "none found",
        },
        "age": describe(ages),
        "age_outside_16_99": bad_age,
        "postal_code_unique": None,  # high-cardinality hashed id; not profiled further
    }
    return prof, ids


def profile_transactions(group_of: dict[str, str], customers: set[str]) -> dict:
    path = raw_file(RAW_TRANSACTIONS)
    print(f"Profiling {path.name} (streaming ~32M rows, takes a few minutes) …")
    prog = Progress("transactions")
    cols = ["t_dat", "customer_id", "article_id", "price", "sales_channel_id"]
    miss = Counter()
    bad_date = bad_price = nonpos_price = 0
    unknown_article = unknown_customer = 0
    n = 0
    price_sum = 0.0
    price_min, price_max = float("inf"), float("-inf")
    sample_all: list[float] = []
    sample_by_group: dict[str, list[float]] = defaultdict(list)
    channels = Counter()
    d_min, d_max = date.max, date.min
    per_day = Counter()
    articles_seen, customers_seen = set(), set()
    # exact duplicate rows (identical date, customer, article, price, channel)
    dup_rows = 0
    cur_day, seen_today = None, set()
    for r in read_csv(path):
        prog.tick()
        n += 1
        for c in cols:
            if not r.get(c):
                miss[c] += 1
        d = parse_date(r["t_dat"])
        if d is None:
            bad_date += 1
        else:
            d_min, d_max = min(d_min, d), max(d_max, d)
            per_day[d] += 1
        try:
            p = float(r["price"])
        except (TypeError, ValueError):
            bad_price += 1
            p = None
        if p is not None:
            if p <= 0:
                nonpos_price += 1
            price_sum += p
            price_min, price_max = min(price_min, p), max(price_max, p)
            if n % PRICE_SAMPLE_EVERY == 0:
                sample_all.append(p)
                sample_by_group[group_of.get(r["article_id"], "Unknown")].append(p)
        a, c = r["article_id"], r["customer_id"]
        if a not in group_of:
            unknown_article += 1
        if c not in customers:
            unknown_customer += 1
        articles_seen.add(a)
        customers_seen.add(c)
        channels[r["sales_channel_id"]] += 1
        if r["t_dat"] != cur_day:
            cur_day, seen_today = r["t_dat"], set()
        key = (c, a, r["price"], r["sales_channel_id"])
        if key in seen_today:
            dup_rows += 1
        else:
            seen_today.add(key)

    days = (d_max - d_min).days + 1
    # Price-outlier fences per product type, on log(price): prices are right-skewed and a
    # coat should be compared with coats, not with socks. Q1 - 3·IQR .. Q3 + 3·IQR of
    # log(price); used by step 2.
    fences = {}
    for g, vals in sample_by_group.items():
        pos = [v for v in vals if v > 0]
        if len(pos) < 50:
            continue
        q1, q3 = np.percentile(np.log(pos), [25, 75])
        iqr = q3 - q1
        fences[g] = {"low": float(np.exp(q1 - 3 * iqr)), "high": float(np.exp(q3 + 3 * iqr)), "sample": len(pos)}
    est_outliers = 0
    for g, vals in sample_by_group.items():
        f = fences.get(g)
        if f:
            a = np.asarray(vals)
            est_outliers += int(((a < f["low"]) | (a > f["high"])).sum())
    return {
        "file": path.name,
        "rows": n,
        "columns": len(cols),
        "column_names": cols,
        "missing": missing_counts(miss, n, cols),
        "invalid_dates": bad_date,
        "non_numeric_prices": bad_price,
        "zero_or_negative_prices": nonpos_price,
        "date_range": [d_min.isoformat(), d_max.isoformat()],
        "days_covered": days,
        "days_with_no_sales": days - len(per_day),
        "rows_per_day": describe(list(per_day.values())),
        "busiest_day": max(per_day, key=per_day.get).isoformat(),
        "price_exact": {"min": price_min, "max": price_max, "mean": price_sum / max(n, 1)},
        "price_sample_every_nth_row": PRICE_SAMPLE_EVERY,
        "price_sample": describe(sample_all),
        "price_outlier_fences_by_product_type": fences,
        "price_outliers_estimated": est_outliers * PRICE_SAMPLE_EVERY,
        "sales_channel": dict(channels),
        "unique_articles": len(articles_seen),
        "unique_customers": len(customers_seen),
        "rows_with_unknown_article": unknown_article,
        "rows_with_unknown_customer": unknown_customer,
        "exact_duplicate_rows": dup_rows,
        "duplicate_note": "H&M writes one row per unit sold, so an identical row means the same "
                          "customer bought 2+ units of the same item that day; not an error.",
        "price_note": "Prices are scaled by H&M (not real currency), roughly 0 to 0.6.",
    }


def main() -> None:
    t0 = time.time()
    articles, group_of = profile_articles()
    customers, customer_ids = profile_customers()
    transactions = profile_transactions(group_of, customer_ids)
    out = {
        "stage": "RAW (before cleaning)",
        "generated": date.today().isoformat(),
        "articles": articles,
        "customers": customers,
        "transactions": transactions,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    write_json(RAW_PROFILE_JSON, out)
    t = transactions
    print(f"\nRAW transactions: {t['rows']:,} rows · {t['unique_customers']:,} customers · "
          f"{t['unique_articles']:,} articles · {t['exact_duplicate_rows']:,} repeated rows")
    print(f"Saved {RAW_PROFILE_JSON} in {out['runtime_seconds']}s")


if __name__ == "__main__":
    main()
