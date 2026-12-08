"""UCI Online Retail II: profile the raw file, clean it with logged rules, report.

The admin's "Revenue by country" figures (ml/analytics/sales_by_country) are built from this
dataset. Before this script they were computed on the raw rows, so duplicate rows
were counted twice and postage, fees and manual adjustments were counted as sales.

Steps, all in one pass over the workbook (about 1.07M rows):
  1. profile the raw rows (missing values, duplicates, invalid values)
  2. apply rules R1 to R10, logging rows before / after and values changed
  3. profile the clean rows and write a before-vs-after report

Outputs
  ml/datasets/cleaned/retail/online_retail_clean.csv     (git-ignored, ~90 MB)
  ml/datasets/samples/retail_samples/online_retail_clean_head.csv   (first 200 rows)
  ml/data_cleaning/online_retail/reports/retail_01_raw_profile.json
  ml/data_cleaning/online_retail/reports/retail_02_cleaning_log.json
  ml/data_cleaning/online_retail/reports/retail_02_clean_profile.json
  ml/data_cleaning/online_retail/reports/RETAIL_BEFORE_AFTER.md

Run:  backend/.venv/Scripts/python.exe -I ml/data_cleaning/online_retail/profile_and_clean.py
"""

from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ML = HERE.parents[1]
sys.path.insert(0, str(HERE))
from xlsx_reader import iter_records  # noqa: E402

RAW_CANDIDATES = [
    ML / "datasets" / "raw" / "online+retail+ii" / "online_retail_II.xlsx",
    ML / "datasets" / "raw" / "online_retail_II.xlsx",
    ML / "datasets" / "raw" / "online_retail_II.xlsx",
]
CLEAN_DIR = ML / "datasets" / "cleaned" / "retail"
SAMPLE_DIR = ML / "datasets" / "samples" / "retail_samples"
REPORTS = HERE / "reports"

COLUMNS = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"]

# Stock codes that are not merchandise. Found by listing every code that is not the
# usual 5 digits + optional letters, then reading their descriptions. DCGS* and SP1002
# are real products and are kept.
NON_PRODUCT = {
    "POST": "postage", "DOT": "dotcom postage", "C2": "carriage", "C3": "carriage",
    "M": "manual entry", "m": "manual entry", "D": "discount", "S": "samples",
    "BANK CHARGES": "bank charges", "AMAZONFEE": "Amazon fee", "CRUK": "charity commission",
    "ADJUST": "manual adjustment", "ADJUST2": "manual adjustment", "B": "bad-debt adjustment",
    "TEST001": "test product", "TEST002": "test product", "GIFT": "gift voucher",
}
VOUCHER = re.compile(r"^gift_\d+_\d+$")
EXCEL_EPOCH = datetime(1899, 12, 30)


def num(v: str) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def profile(rows: list[dict], numeric: bool) -> dict:
    """Same measurements before and after cleaning so the two can be compared."""
    n = len(rows)
    missing = {c: sum(1 for r in rows if str(r.get(c, "")).strip() == "") for c in COLUMNS}
    dup = n - len({tuple(str(r.get(c, "")) for c in COLUMNS) for r in rows})
    q = [r["Quantity"] if numeric else num(r["Quantity"]) for r in rows]
    p = [r["Price"] if numeric else num(r["Price"]) for r in rows]
    codes = [str(r["StockCode"]).strip() for r in rows]
    countries = Counter(str(r["Country"]).strip() for r in rows)
    customers = {str(r["Customer ID"]).strip() for r in rows} - {""}
    value = sum(a * b for a, b in zip(q, p) if a is not None and b is not None)
    return {
        "rows": n,
        "missing": missing,
        "exact_duplicate_rows": dup,
        "unparseable_quantity_or_price": sum(1 for a, b in zip(q, p) if a is None or b is None),
        "cancellation_lines": sum(1 for r in rows if str(r["Invoice"]).upper().startswith("C")),
        "quantity_le_0": sum(1 for a in q if a is not None and a <= 0),
        "price_le_0": sum(1 for b in p if b is not None and b <= 0),
        "non_product_lines": sum(1 for c in codes if c in NON_PRODUCT or VOUCHER.match(c)),
        "unspecified_country": countries.get("Unspecified", 0),
        "countries": len(countries),
        "customers": len(customers),
        "net_value_gbp": round(value, 2),
    }


def main() -> None:
    src = next((p for p in RAW_CANDIDATES if p.exists()), None)
    if src is None:
        raise SystemExit("online_retail_II.xlsx not found; tried:\n  " + "\n  ".join(map(str, RAW_CANDIDATES)))

    print(f"Reading {src.name} ...")
    raw = [rec for _, rec in iter_records(src)]
    print(f"  {len(raw):,} rows")
    before = profile(raw, numeric=False)
    log: list[dict] = []

    def step(rule: str, desc: str, rows_before: int, rows_after: int, changed: int = 0, **extra):
        log.append({"rule": rule, "description": desc, "rows_before": rows_before, "rows_after": rows_after,
                    "rows_removed": rows_before - rows_after, "values_changed": changed, **extra})
        print(f"  {rule}: {desc}: {rows_before:,} -> {rows_after:,} (changed {changed:,})")

    # R1 unparseable rows
    rows = []
    for r in raw:
        q, p = num(r["Quantity"]), num(r["Price"])
        if q is None or p is None or not r["Invoice"].strip() or not r["StockCode"].strip():
            continue
        rows.append({**r, "Quantity": q, "Price": p, "Invoice": r["Invoice"].strip(), "StockCode": r["StockCode"].strip()})
    step("R1", "drop rows with no invoice / stock code or a non-numeric quantity or price", len(raw), len(rows))

    # R2 exact duplicates (same invoice, product, quantity, time, price, customer)
    seen, kept = set(), []
    for r in rows:
        k = tuple(str(r[c]) for c in COLUMNS)
        if k not in seen:
            seen.add(k)
            kept.append(r)
    step("R2", "drop exact duplicate rows (the same line entered twice)", len(rows), len(kept))
    rows = kept

    # R3 non-merchandise lines
    dropped = Counter()
    kept = []
    for r in rows:
        c = r["StockCode"]
        if c in NON_PRODUCT or VOUCHER.match(c):
            dropped["gift voucher" if VOUCHER.match(c) else NON_PRODUCT[c]] += 1
        else:
            kept.append(r)
    step("R3", "drop non-merchandise lines (postage, fees, discounts, manual and bad-debt adjustments, tests, vouchers)",
         len(rows), len(kept), by_kind=dict(dropped.most_common()))
    rows = kept

    # R4 price <= 0
    kept = [r for r in rows if r["Price"] > 0]
    step("R4", "drop lines with price 0 or below (free or write-off lines, no sale value)", len(rows), len(kept))
    rows = kept

    # R5 non-positive quantity on a normal invoice = stock write-off, not a sale
    kept = [r for r in rows if r["Quantity"] > 0 or r["Invoice"].upper().startswith("C")]
    step("R5", "drop quantity 0 or below on a non-cancelled invoice (stock write-offs)", len(rows), len(kept))
    rows = kept

    # R6 cancellations kept as returns (negative quantity), so revenue is net of returns
    odd = [r for r in rows if r["Invoice"].upper().startswith("C") and r["Quantity"] > 0]
    rows = [r for r in rows if not (r["Invoice"].upper().startswith("C") and r["Quantity"] > 0)]
    for r in rows:
        r["is_return"] = 1 if r["Invoice"].upper().startswith("C") else 0
    step("R6", "keep cancellation invoices (C...) as returns with negative quantity; revenue becomes net of returns "
         "(cancellations with a positive quantity are dropped)", len(rows) + len(odd), len(rows),
         returns=sum(r["is_return"] for r in rows))

    # R7 missing customer id -> guest
    changed = 0
    for r in rows:
        cid = r["Customer ID"].strip()
        if cid == "":
            changed += 1
            r["Customer ID"] = ""
            r["is_guest"] = 1
        else:
            r["Customer ID"] = str(int(float(cid)))  # '13085.0' -> '13085'
            r["is_guest"] = 0
    step("R7", "missing Customer ID kept as a guest purchase (is_guest = 1): counted in revenue, not in customer counts",
         len(rows), len(rows), changed)

    # R8 missing description -> most common description of the same stock code
    by_code: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        d = r["Description"].strip()
        if d:
            by_code[r["StockCode"]][d] += 1
    changed = unknown = 0
    for r in rows:
        if not r["Description"].strip():
            best = by_code[r["StockCode"]].most_common(1)
            r["Description"] = best[0][0] if best else "Unknown"
            changed += 1
            unknown += 0 if best else 1
        else:
            r["Description"] = " ".join(r["Description"].split())
    step("R8", "missing Description filled with the most common description of the same stock code", len(rows), len(rows),
         changed, left_unknown=unknown)

    # R9 'Unspecified' country -> 'Unknown'
    changed = 0
    for r in rows:
        r["Country"] = r["Country"].strip()
        if r["Country"] in ("", "Unspecified"):
            r["Country"] = "Unknown"
            changed += 1
    step("R9", "country 'Unspecified' relabelled 'Unknown' (kept in totals, not ranked as a country)", len(rows), len(rows), changed)

    # R10 Excel serial dates -> ISO timestamps
    changed = 0
    for r in rows:
        v = num(r["InvoiceDate"])
        if v is not None:
            r["InvoiceDate"] = (EXCEL_EPOCH + timedelta(days=v)).strftime("%Y-%m-%d %H:%M")
            changed += 1
    step("R10", "InvoiceDate converted from Excel serial numbers to timestamps", len(rows), len(rows), changed)

    after = profile(rows, numeric=True)
    after["returns_value_gbp"] = round(sum(r["Quantity"] * r["Price"] for r in rows if r["is_return"]), 2)
    after["guest_value_gbp"] = round(sum(r["Quantity"] * r["Price"] for r in rows if r["is_guest"]), 2)
    dates = sorted(r["InvoiceDate"] for r in rows)
    after["date_range"] = [dates[0], dates[-1]]

    # Write clean file + sample
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    out_cols = ["invoice", "stock_code", "description", "quantity", "invoice_date", "price", "customer_id",
                "country", "is_return", "is_guest", "line_value"]

    def as_out(r):
        return [r["Invoice"], r["StockCode"], r["Description"], int(r["Quantity"]), r["InvoiceDate"], r["Price"],
                r["Customer ID"], r["Country"], r["is_return"], r["is_guest"], round(r["Quantity"] * r["Price"], 2)]

    clean_path = CLEAN_DIR / "online_retail_clean.csv"
    with open(clean_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(out_cols)
        for r in rows:
            w.writerow(as_out(r))
    with open(SAMPLE_DIR / "online_retail_clean_head.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(out_cols)
        for r in rows[:200]:
            w.writerow(as_out(r))

    generated = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "retail_01_raw_profile.json").write_text(json.dumps({"source": src.name, "generated": generated, **before}, indent=2), encoding="utf-8")
    (REPORTS / "retail_02_cleaning_log.json").write_text(json.dumps({"generated": generated, "steps": log}, indent=2), encoding="utf-8")
    (REPORTS / "retail_02_clean_profile.json").write_text(json.dumps({"generated": generated, **after}, indent=2), encoding="utf-8")
    write_report(before, after, log, generated)
    print(f"Wrote {clean_path} and reports/RETAIL_BEFORE_AFTER.md")


def write_report(b: dict, a: dict, log: list[dict], generated: str) -> None:
    f = lambda v: f"{v:,}" if isinstance(v, int) else f"£{v:,.0f}"  # noqa: E731
    lines = [
        "# UCI Online Retail II: before and after cleaning",
        "",
        f"Generated {generated} by [`profile_and_clean.py`](../profile_and_clean.py).",
        "This dataset feeds the admin's **Revenue by country** panel (`ml/analytics/sales_by_country`).",
        "",
        "## Summary",
        "",
        "| Measure | Raw | Clean |",
        "|---|---|---|",
    ]
    for key, label in [("rows", "Rows"), ("exact_duplicate_rows", "Exact duplicate rows"),
                       ("unparseable_quantity_or_price", "Unparseable quantity or price"),
                       ("non_product_lines", "Non-merchandise lines (postage, fees, adjustments...)"),
                       ("price_le_0", "Lines with price 0 or below"),
                       ("quantity_le_0", "Lines with quantity 0 or below (returns after cleaning)"),
                       ("cancellation_lines", "Cancellation lines"),
                       ("unspecified_country", "Country 'Unspecified'"), ("countries", "Countries"),
                       ("customers", "Distinct customers"), ("net_value_gbp", "Sum of quantity x price")]:
        lines.append(f"| {label} | {f(b[key])} | {f(a[key])} |")
    lines += ["", "Missing values per column:", "", "| Column | Raw | Clean |", "|---|---|---|"]
    for c in COLUMNS:
        note = " (guest purchases, kept and flagged)" if c == "Customer ID" and a["missing"][c] else ""
        lines.append(f"| {c} | {b['missing'][c]:,} | {a['missing'][c]:,}{note} |")
    lines += ["", "## Rules applied, in order", "", "| Rule | What | Rows before | Rows after | Removed | Values changed |",
              "|---|---|---|---|---|---|"]
    for s in log:
        lines.append(f"| {s['rule']} | {s['description']} | {s['rows_before']:,} | {s['rows_after']:,} | "
                     f"{s['rows_removed']:,} | {s['values_changed']:,} |")
    r3 = next(s for s in log if s["rule"] == "R3")
    r8 = next(s for s in log if s["rule"] == "R8")
    guest_share = 100 * a["missing"]["Customer ID"] / a["rows"]
    r8_text = (f"filled {r8['values_changed']:,} blank descriptions from the same stock code"
               if r8["values_changed"] else
               f"no blank descriptions were left by this point: all {b['missing']['Description']:,} blank ones "
               "were on zero-price lines already removed by R4")
    lines += ["", "Non-merchandise lines removed by R3: " + ", ".join(f"{k} {v:,}" for k, v in r3["by_kind"].items()) + "."]
    lines += [
        "",
        "## Why each choice",
        "",
        "- **Duplicates (R2):** identical in every column, including the time to the minute, so the same line was "
        "entered twice. Counting it twice inflates units and revenue. Some may be the same item scanned twice in "
        f"one order, which the file cannot tell apart; this is the usual treatment of this dataset, and it touches "
        f"{100 * b['exact_duplicate_rows'] / b['rows']:.1f}% of rows.",
        "- **Non-merchandise (R3):** postage, Amazon fees and bad-debt adjustments are money movements, not product "
        "sales. Left in, a single bad-debt adjustment or Amazon fee line swings a country's revenue.",
        "- **Price 0 or below (R4) and write-offs (R5):** no sale took place.",
        "- **Returns (R6):** cancellations are kept with their negative quantity, so revenue is net of returns. "
        f"Returns after cleaning come to {f(abs(a['returns_value_gbp']))}.",
        f"- **Guests (R7):** {guest_share:.0f}% of lines have no customer id. Dropping them would remove real sales, so they "
        f"stay in revenue ({f(a['guest_value_gbp'])}) and are left out of customer counts only.",
        f"- **Descriptions (R8):** {r8_text}. Descriptions are not used in any figure.",
        "- **'Unspecified' country (R9):** kept in totals but labelled 'Unknown' so it is not ranked as a market.",
        "",
        f"Clean data covers {a['date_range'][0]} to {a['date_range'][1]}.",
        "",
    ]
    (REPORTS / "RETAIL_BEFORE_AFTER.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
