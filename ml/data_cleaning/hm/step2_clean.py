"""STEP 2 · Clean, encode and aggregate the H&M data ("AFTER cleaning").

Every rule below is logged with the number of rows it touched, so the report can
show exactly what changed between the raw and the clean data.

CUSTOMERS  (customers.csv)
  C1  drop duplicate customer_id
  C2  FN / Active: missing means "not subscribed"          -> 0
  C3  club_member_status missing                           -> "UNKNOWN"
  C4  fashion_news_frequency: "None", "NONE", missing       -> "NONE"   (one label)
  C5  age outside 16..99 -> missing; missing age -> median age, plus an age_missing flag
  C6  drop postal_code (hashed id with ~350k values: no signal, privacy risk)
  C7  encode the 64-character customer_id as a small integer customer_idx

ARTICLES  (articles.csv)
  A1  drop duplicate article_id
  A2  drop numeric code columns that only repeat a name column (product_type_no, …)
  A3  placeholder labels ("Unknown", "undefined", "-1")    -> "Unknown"
  A4  detail_desc missing -> "" plus has_description flag; collapse whitespace
  A5  add store_category, segment (Women, Men, Kids, Sport) and is_fashion

TRANSACTIONS  (transactions_train.csv)
  T1  drop rows with a missing field, an invalid date or a non-numeric price
  T2  drop rows with price <= 0
  T3  drop rows whose article or customer does not exist (referential integrity)
  T4  drop price outliers: log(price) outside Q1 - 3·IQR .. Q3 + 3·IQR of the article's
      product type (fences measured in step 1; a coat is compared with coats)
  T5  merge identical rows (same day, customer, article, price, channel) into one
      line with a quantity column: H&M writes one row per unit sold
  T6  encode customer_idx, add week_start (Monday) for weekly modelling

Outputs (git-ignored, large)  ml/datasets/cleaned/hm/
  hm_customers_clean.csv, hm_customer_index.csv, hm_articles_clean.csv,
  hm_transactions_clean.csv,
  hm_weekly_total.csv, hm_weekly_category.csv, hm_customer_activity.csv,
  hm_article_sales.csv
Samples (first 200 rows, committed)  ml/datasets/samples/hm_samples/
Reports (committed)  ml/data_cleaning/hm/reports/hm_02_cleaning_log.json,
                     ml/data_cleaning/hm/reports/hm_02_clean_profile.json

Run (after step 1):
  backend/.venv/Scripts/python.exe ml/data_cleaning/hm/step2_clean.py
"""

from __future__ import annotations

import csv
import re
import time
from collections import Counter, defaultdict
from datetime import date, timedelta
from statistics import median

from hm_common import (
    CLEAN_DIR, CLEAN_PROFILE_JSON, CLEANING_LOG_JSON, FASHION_CATEGORIES, INDEX_TO_SEGMENT,
    RAW_ARTICLES, RAW_CUSTOMERS, RAW_PROFILE_JSON, RAW_TRANSACTIONS, SAMPLE_DIR, Progress,
    describe, load_json, parse_date, raw_file, read_csv, store_category, write_json,
)

PLACEHOLDERS = {"Unknown", "undefined", "Undefined", "-1", ""}
SAMPLE_ROWS = 200
PRICE_SAMPLE_EVERY = 10

log: list[dict] = []


def record(table: str, rule: str, description: str, rows_before: int, rows_after: int,
           values_changed: int = 0, examples: list | None = None) -> None:
    entry = {
        "table": table, "rule": rule, "description": description,
        "rows_before": rows_before, "rows_after": rows_after,
        "rows_removed": rows_before - rows_after, "values_changed": values_changed,
    }
    if examples:
        entry["examples"] = examples[:3]
    log.append(entry)
    extra = f", {values_changed:,} values changed" if values_changed else ""
    print(f"  {rule}: {rows_before:,} -> {rows_after:,} rows{extra}  ({description})")


class SampledWriter:
    """CSV writer that also keeps the first rows as a small committed sample."""

    def __init__(self, name: str, header: list[str]):
        CLEAN_DIR.mkdir(parents=True, exist_ok=True)
        SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
        self.f = (CLEAN_DIR / name).open("w", encoding="utf-8", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(header)
        self.sample = [header]
        self.name = name
        self.rows = 0

    def write(self, row: list) -> None:
        self.w.writerow(row)
        self.rows += 1
        if len(self.sample) <= SAMPLE_ROWS:
            self.sample.append(row)

    def close(self) -> None:
        self.f.close()
        with (SAMPLE_DIR / self.name.replace(".csv", "_sample.csv")).open("w", encoding="utf-8", newline="") as f:
            csv.writer(f).writerows(self.sample)


# ------------------------------------------------------------------ customers


def clean_customers() -> tuple[dict[str, int], dict]:
    print("Cleaning customers …")
    rows = list(read_csv(raw_file(RAW_CUSTOMERS)))
    n0 = len(rows)

    seen, unique = set(), []
    for r in rows:
        if r["customer_id"] not in seen:
            seen.add(r["customer_id"])
            unique.append(r)
    record("customers", "C1", "drop duplicate customer_id", n0, len(unique))
    rows = unique

    changed = 0
    for r in rows:
        for c in ("FN", "Active"):
            if not r[c]:
                r[c] = "0"
                changed += 1
            r[c] = str(int(float(r[c])))
    record("customers", "C2", "FN, Active missing -> 0", len(rows), len(rows), changed)

    changed = sum(1 for r in rows if not r["club_member_status"])
    for r in rows:
        r["club_member_status"] = r["club_member_status"] or "UNKNOWN"
    record("customers", "C3", "club_member_status missing -> UNKNOWN", len(rows), len(rows), changed)

    changed = 0
    for r in rows:
        v = (r["fashion_news_frequency"] or "").strip()
        new = "NONE" if v.upper() in ("", "NONE") else v
        if new != v:
            changed += 1
        r["fashion_news_frequency"] = new
    record("customers", "C4", "fashion_news_frequency 'None', missing -> NONE", len(rows), len(rows), changed)

    valid = [float(r["age"]) for r in rows if r["age"] and 16 <= float(r["age"]) <= 99]
    med = float(median(valid))
    out_of_range = missing = 0
    for r in rows:
        a = float(r["age"]) if r["age"] else None
        if a is not None and not 16 <= a <= 99:
            out_of_range += 1
            a = None
        if a is None:
            missing += 1
            r["age"], r["age_missing"] = med, 1
        else:
            r["age"], r["age_missing"] = a, 0
    record("customers", "C5", f"age outside 16..99 ({out_of_range:,}) or missing -> median {med:g}, flag age_missing",
           len(rows), len(rows), missing)

    record("customers", "C6", "drop postal_code column (hashed, ~350k values)", len(rows), len(rows))

    index: dict[str, int] = {}
    w = SampledWriter("hm_customers_clean.csv",
                      ["customer_idx", "age", "age_missing", "fn", "active", "club_member_status",
                       "fashion_news_frequency"])
    wi = SampledWriter("hm_customer_index.csv", ["customer_idx", "customer_id"])
    for i, r in enumerate(rows):
        index[r["customer_id"]] = i
        w.write([i, int(r["age"]), r["age_missing"], r["FN"], r["Active"], r["club_member_status"],
                 r["fashion_news_frequency"]])
        wi.write([i, r["customer_id"]])
    w.close()
    wi.close()
    record("customers", "C7", "customer_id (64 chars) -> customer_idx (int), mapping saved", len(rows), len(rows))

    prof = {
        "rows": len(rows),
        "columns": 7,
        "missing_values": 0,
        "age": describe([r["age"] for r in rows]),
        "age_imputed": missing,
        "club_member_status": dict(Counter(r["club_member_status"] for r in rows)),
        "fashion_news_frequency": dict(Counter(r["fashion_news_frequency"] for r in rows)),
        "FN": dict(Counter(r["FN"] for r in rows)),
        "Active": dict(Counter(r["Active"] for r in rows)),
    }
    return index, prof


# ------------------------------------------------------------------ articles


def clean_articles() -> tuple[dict[str, dict], dict]:
    print("Cleaning articles …")
    rows = list(read_csv(raw_file(RAW_ARTICLES)))
    n0 = len(rows)
    seen, unique = set(), []
    for r in rows:
        if r["article_id"] not in seen:
            seen.add(r["article_id"])
            unique.append(r)
    record("articles", "A1", "drop duplicate article_id", n0, len(unique))
    rows = unique

    raw_cols = list(rows[0].keys())
    dropped = [c for c in raw_cols if c.endswith(("_no", "_id", "_code")) and c not in ("article_id", "product_code")]
    record("articles", "A2", f"drop {len(dropped)} numeric code columns that repeat a name column",
           len(rows), len(rows))

    label_cols = ["product_type_name", "product_group_name", "graphical_appearance_name", "colour_group_name",
                  "perceived_colour_value_name", "perceived_colour_master_name", "department_name",
                  "index_name", "index_group_name", "section_name", "garment_group_name"]
    changed = 0
    for r in rows:
        for c in label_cols:
            if r[c].strip() in PLACEHOLDERS and r[c] != "Unknown":
                r[c] = "Unknown"
                changed += 1
    record("articles", "A3", "placeholder labels (undefined, -1, blank) -> Unknown", len(rows), len(rows), changed)

    changed = 0
    for r in rows:
        d = re.sub(r"\s+", " ", (r["detail_desc"] or "")).strip()
        if not r["detail_desc"]:
            changed += 1
        r["detail_desc"] = d
        r["has_description"] = int(bool(d))
    record("articles", "A4", "detail_desc missing -> '' with has_description flag", len(rows), len(rows), changed)

    articles: dict[str, dict] = {}
    cols = ["article_id", "product_code", "prod_name", "product_type_name", "product_group_name",
            "colour_group_name", "perceived_colour_master_name", "graphical_appearance_name",
            "index_group_name", "garment_group_name", "section_name", "store_category", "segment",
            "is_fashion", "has_description", "detail_desc"]
    w = SampledWriter("hm_articles_clean.csv", cols)
    for r in rows:
        r["store_category"] = store_category(r["product_group_name"], r["product_type_name"],
                                             r["garment_group_name"], r["index_group_name"])
        r["segment"] = INDEX_TO_SEGMENT.get(r["index_group_name"], "Other")
        r["is_fashion"] = int(r["store_category"] in FASHION_CATEGORIES)
        w.write([r[c] for c in cols])
        articles[r["article_id"]] = {"type": r["product_type_name"], "category": r["store_category"],
                                     "segment": r["segment"]}
    w.close()
    record("articles", "A5", "add store_category, segment, is_fashion", len(rows), len(rows))

    prof = {
        "rows": len(rows),
        "columns": len(cols),
        "columns_dropped": dropped,
        "missing_values": 0,
        "without_description": sum(1 for r in rows if not r["has_description"]),
        "store_category": dict(Counter(r["store_category"] for r in rows).most_common()),
        "segment": dict(Counter(r["segment"] for r in rows)),
        "fashion_articles": sum(r["is_fashion"] for r in rows),
    }
    return articles, prof


# ------------------------------------------------------------------ transactions


def clean_transactions(customers: dict[str, int], articles: dict[str, dict]) -> dict:
    print("Cleaning transactions (streaming ~32M rows, takes several minutes) …")
    fences = load_json(RAW_PROFILE_JSON)["transactions"]["price_outlier_fences_by_product_type"]
    prog = Progress("transactions")

    n_in = n_t1 = n_t2 = n_t3 = n_t4 = 0
    ex: dict[str, list] = defaultdict(list)

    tx = SampledWriter("hm_transactions_clean.csv",
                       ["t_dat", "week_start", "customer_idx", "article_id", "price", "sales_channel_id", "quantity"])

    weekly = defaultdict(lambda: [0, 0.0, 0, 0, set()])   # week -> units, revenue, lines, online units, customers
    weekly_cat = defaultdict(lambda: [0, 0.0, 0])          # (week, category, segment) -> units, revenue, lines
    cust = {}                                              # idx -> [first, last, visits, units, spend, online]
    art = defaultdict(lambda: [0, 0.0, None, None])        # article -> units, revenue, first, last
    price_sample, qty = [], Counter()

    def flush(day: str, wk: str, d: date, buffer: dict) -> int:
        lines = 0
        for (ci, a, price_s, ch), q in buffer.items():
            p = float(price_s)
            tx.write([day, wk, ci, a, price_s, ch, q])
            lines += 1
            qty[min(q, 10)] += 1
            meta = articles[a]
            wt = weekly[wk]
            wt[0] += q; wt[1] += p * q; wt[2] += 1; wt[3] += q if ch == "2" else 0; wt[4].add(ci)
            wc = weekly_cat[(wk, meta["category"], meta["segment"])]
            wc[0] += q; wc[1] += p * q; wc[2] += 1
            c = cust.get(ci)
            if c is None:
                cust[ci] = [d, d, 1, q, p * q, q if ch == "2" else 0]
            else:
                if c[1] != d:
                    c[2] += 1
                c[1] = d; c[3] += q; c[4] += p * q; c[5] += q if ch == "2" else 0
            s = art[a]
            s[0] += q; s[1] += p * q
            s[2] = s[2] or d; s[3] = d
            if lines % PRICE_SAMPLE_EVERY == 0:
                price_sample.append(p)
        return lines

    cur_day, cur_date, cur_week, buffer = None, None, None, defaultdict(int)
    total_lines = 0
    for r in read_csv(raw_file(RAW_TRANSACTIONS)):
        prog.tick()
        n_in += 1
        # T1 structural validity
        d = parse_date(r["t_dat"] or "")
        try:
            p = float(r["price"])
        except (TypeError, ValueError):
            p = None
        if d is None or p is None or not r["customer_id"] or not r["article_id"] or not r["sales_channel_id"]:
            if len(ex["T1"]) < 3:
                ex["T1"].append(dict(r))
            continue
        n_t1 += 1
        # T2 price must be positive
        if p <= 0:
            if len(ex["T2"]) < 3:
                ex["T2"].append(dict(r))
            continue
        n_t2 += 1
        # T3 referential integrity
        ci = customers.get(r["customer_id"])
        meta = articles.get(r["article_id"])
        if ci is None or meta is None:
            if len(ex["T3"]) < 3:
                ex["T3"].append(dict(r))
            continue
        n_t3 += 1
        # T4 price outliers per product type (fences on log price from step 1)
        f = fences.get(meta["type"])
        if f and not f["low"] <= p <= f["high"]:
            if len(ex["T4"]) < 3:
                ex["T4"].append({**r, "product_type": meta["type"], "fence_low": round(f["low"], 5), "fence_high": round(f["high"], 5)})
            continue
        n_t4 += 1
        # T5 merge identical rows of the same day into a quantity
        if r["t_dat"] != cur_day:
            if buffer:
                total_lines += flush(cur_day, cur_week, cur_date, buffer)
            new_week = (d - timedelta(days=d.weekday())).isoformat()
            if cur_week and new_week != cur_week and isinstance(weekly[cur_week][4], set):
                weekly[cur_week][4] = len(weekly[cur_week][4])  # rows are date-ordered: week is complete
            cur_day, cur_date, cur_week = r["t_dat"], d, new_week
            buffer = defaultdict(int)
        buffer[(ci, r["article_id"], r["price"], r["sales_channel_id"])] += 1
    if buffer:
        total_lines += flush(cur_day, cur_week, cur_date, buffer)
    tx.close()

    record("transactions", "T1", "drop rows with missing field, invalid date or non-numeric price", n_in, n_t1,
           examples=ex["T1"])
    record("transactions", "T2", "drop rows with price <= 0", n_t1, n_t2, examples=ex["T2"])
    record("transactions", "T3", "drop rows pointing at an unknown article or customer", n_t2, n_t3,
           examples=ex["T3"])
    record("transactions", "T4", "drop price outliers (log price outside Q1-3·IQR..Q3+3·IQR of its product type)", n_t3, n_t4,
           examples=ex["T4"])
    record("transactions", "T5", "merge identical same-day rows into one line with quantity", n_t4, total_lines,
           values_changed=n_t4 - total_lines)
    record("transactions", "T6", "encode customer_idx, add week_start", total_lines, total_lines)

    # ---- aggregates for modelling
    print("Writing aggregates …")
    weeks = sorted(weekly)
    w = SampledWriter("hm_weekly_total.csv",
                      ["week_start", "days_in_data", "units", "revenue", "line_items", "customers", "avg_price",
                       "online_share"])
    data_start = min(c[0] for c in cust.values())
    data_end = max(c[1] for c in cust.values())
    for wk in weeks:
        u, rev, lines, online, cs = weekly[wk]
        ws = date.fromisoformat(wk)
        days = sum(1 for k in range(7) if data_start <= ws + timedelta(days=k) <= data_end)
        n_cust = len(cs) if isinstance(cs, set) else cs
        w.write([wk, days, u, round(rev, 4), lines, n_cust, round(rev / u, 6), round(online / u, 4)])
    w.close()

    w = SampledWriter("hm_weekly_category.csv", ["week_start", "store_category", "segment", "units", "revenue",
                                                 "line_items"])
    for (wk, cat, seg), (u, rev, lines) in sorted(weekly_cat.items()):
        w.write([wk, cat, seg, u, round(rev, 4), lines])
    w.close()

    w = SampledWriter("hm_customer_activity.csv",
                      ["customer_idx", "first_purchase", "last_purchase", "visits", "units", "spend", "online_share"])
    for ci in sorted(cust):
        f0, l0, visits, units, spend, online = cust[ci]
        w.write([ci, f0.isoformat(), l0.isoformat(), visits, units, round(spend, 4), round(online / units, 4)])
    w.close()

    w = SampledWriter("hm_article_sales.csv", ["article_id", "units", "revenue", "avg_price", "first_sale",
                                               "last_sale"])
    for a in sorted(art):
        u, rev, f0, l0 = art[a]
        w.write([a, u, round(rev, 4), round(rev / u, 6), f0.isoformat(), l0.isoformat()])
    w.close()

    units = sum(v[0] for v in weekly.values())
    return {
        "rows_in": n_in,
        "line_items": total_lines,
        "units_sold": units,
        "columns": 7,
        "missing_values": 0,
        "date_range": [data_start.isoformat(), data_end.isoformat()],
        "weeks": len(weeks),
        "partial_weeks": [weeks[0], weeks[-1]],
        "unique_customers": len(cust),
        "unique_articles": len(art),
        "quantity_per_line": {("10+" if k == 10 else str(k)): v for k, v in sorted(qty.items())},
        "price_sample": describe(price_sample),
        "customers_who_bought_once": sum(1 for c in cust.values() if c[2] == 1),
        "aggregate_files": {
            "hm_weekly_total.csv": len(weeks),
            "hm_weekly_category.csv": len(weekly_cat),
            "hm_customer_activity.csv": len(cust),
            "hm_article_sales.csv": len(art),
        },
    }


def main() -> None:
    t0 = time.time()
    load_json(RAW_PROFILE_JSON)  # step 1 must have run (price fences)
    customers, cust_prof = clean_customers()
    articles, art_prof = clean_articles()
    tx_prof = clean_transactions(customers, articles)
    write_json(CLEANING_LOG_JSON, {"stage": "cleaning log", "generated": date.today().isoformat(), "steps": log})
    write_json(CLEAN_PROFILE_JSON, {
        "stage": "CLEAN (after cleaning)",
        "generated": date.today().isoformat(),
        "customers": cust_prof,
        "articles": art_prof,
        "transactions": tx_prof,
        "runtime_seconds": round(time.time() - t0, 1),
    })
    print(f"\nDone in {time.time() - t0:.0f}s. Clean files in ml/datasets/cleaned/hm/, samples in "
          "ml/datasets/samples/hm_samples/, reports in ml/data_cleaning/hm/reports/.")


if __name__ == "__main__":
    main()
