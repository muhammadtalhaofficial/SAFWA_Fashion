"""Online Retail II · Phase 3: Data Cleaning (steps 13 to 18).

 13  Handle Missing Values        guest checkouts, blank descriptions
 14  Remove Duplicates            lines stored twice
 15  Handle Outliers              write-offs, zero prices, cancellations, huge orders
 16  Fix Data Types               text -> numbers, Excel serials -> dates
 17  Correct Inconsistent Data    non-product codes, 'Unspecified' country, spacing
 18  Remove Irrelevant Features   columns the model does not need; final validation

Steps run in the order the data needs (types first), and the report lists them 13 to 18.

Same rules (R1-R10) as ml/data_cleaning/online_retail/profile_and_clean.py, which builds the
cleaned CSV used by the sales and geography panels; here each rule is shown under its step.
Output: reports/phase03_cleaning.md, work/clean.pkl
Run: backend/.venv/Scripts/python.exe -I ml/pipelines/buy_again_online_retail/phase03_cleaning.py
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

from pipelines.common.report import PhaseReport  # noqa: E402

EXCEL_EPOCH = datetime(1899, 12, 30)
NON_PRODUCT = {
    "POST": "postage", "DOT": "dotcom postage", "C2": "carriage", "C3": "carriage", "M": "manual entry",
    "m": "manual entry", "D": "discount", "S": "samples", "BANK CHARGES": "bank charges", "AMAZONFEE": "Amazon fee",
    "CRUK": "charity commission", "ADJUST": "manual adjustment", "ADJUST2": "manual adjustment",
    "B": "bad-debt adjustment", "TEST001": "test product", "TEST002": "test product", "GIFT": "gift voucher",
}
VOUCHER = re.compile(r"^gift_\d+_\d+$")
COLS = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"]


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def main() -> None:
    c = store.load(HERE, "raw")
    rep = PhaseReport(HERE, 3, "Online Retail II customer repeat purchase", "phase03_cleaning.py")
    rows = [dict(zip(COLS, t)) for t in zip(*(c[k] for k in COLS))]
    del c
    n0 = len(rows)
    log = []

    def track(step, rule, before, after, changed=0):
        log.append((step, rule, before, after, before - after, changed))

    # 16 first: everything else needs numbers and dates (the report still lists it under step 16)
    rep.step(16)
    good = []
    for r in rows:
        qq, pp, dd = num(r["Quantity"]), num(r["Price"]), num(r["InvoiceDate"])
        if qq is None or pp is None or dd is None or not r["Invoice"].strip() or not r["StockCode"].strip():
            continue
        r["Quantity"], r["Price"], r["day"] = qq, pp, dd
        r["Invoice"], r["StockCode"] = r["Invoice"].strip(), r["StockCode"].strip()
        good.append(r)
    track(16, "R1: drop rows whose quantity, price or date is not a number, or with no invoice / stock code",
          len(rows), len(good))
    rows = good
    rep.table(["Column", "Raw type", "Clean type", "How"], [
        ("Quantity", "text", "float", "float(); rows that fail are dropped"),
        ("Price", "text", "float (£)", "float()"),
        ("InvoiceDate", "text (Excel serial, e.g. 40148.3125)", "datetime", "1899-12-30 + serial days"),
        ("Customer ID", "text '13085.0'", "text '13085'", "int(float()) then str"),
        ("Invoice", "text", "text + is_return flag", "leading 'C' means a cancellation"),
    ])
    rep.text(f"{n0 - len(rows):,} rows could not be converted and were dropped.")

    rep.step(14)
    seen, kept = set(), []
    for r in rows:
        k = (r["Invoice"], r["StockCode"], r["Quantity"], r["day"], r["Price"], r["Customer ID"])
        if k not in seen:
            seen.add(k)
            kept.append(r)
    track(14, "R2: drop exact duplicate lines", len(rows), len(kept))
    rep.text(f"Removed **{len(rows) - len(kept):,}** duplicate lines: same invoice, product, quantity, time, price and "
             "customer. The description is left out of the comparison because it is fixed by the product code "
             "(a copy whose description was blank or had extra spaces is still the same line), which is why this is "
             "a little more than the exact-copy count of Phase 2. The first copy is kept.")
    rows = kept

    rep.step(17)
    dropped = Counter()
    kept = []
    for r in rows:
        code = r["StockCode"]
        if code in NON_PRODUCT or VOUCHER.match(code):
            dropped["gift voucher" if VOUCHER.match(code) else NON_PRODUCT[code]] += 1
        else:
            kept.append(r)
    track(17, "R3: drop lines that are not merchandise (postage, fees, discounts, adjustments, tests, vouchers)",
          len(rows), len(kept))
    rows = kept
    changed = 0
    for r in rows:
        co = r["Country"].strip()
        if co in ("", "Unspecified"):
            co = "Unknown"
            changed += 1
        r["Country"] = co
        r["Description"] = " ".join(r["Description"].split())
    track(17, "R9: country 'Unspecified' → 'Unknown'; extra spaces removed from descriptions", len(rows), len(rows), changed)
    rep.table(["Non-product type", "Lines removed"], dropped.most_common())
    rep.text("These lines are money movements, not products a customer chose. Leaving them in would make a "
             "customer who paid postage look like a buyer of an extra item. 'Unspecified' country becomes 'Unknown' "
             "so it is not ranked as a country.")

    rep.step(15)
    before = len(rows)
    rows = [r for r in rows if r["Price"] > 0]
    track(15, "R4: drop lines with price ≤ 0 (free or written off: no sale)", before, len(rows))
    before = len(rows)
    rows = [r for r in rows if r["Quantity"] > 0 or r["Invoice"].upper().startswith("C")]
    track(15, "R5: drop quantity ≤ 0 on a normal invoice (stock write-off)", before, len(rows))
    before = len(rows)
    rows = [r for r in rows if not (r["Invoice"].upper().startswith("C") and r["Quantity"] > 0)]
    for r in rows:
        r["is_return"] = int(r["Invoice"].upper().startswith("C"))
    track(15, "R6: keep cancellations as returns with negative quantity (drop the few with positive quantity)",
          before, len(rows))
    rep.text("Outliers are handled by **meaning**, not by an IQR cut. Price ≤ 0 and write-offs are not sales and "
             "are removed. Cancellations stay as negative lines, so a customer's spend is net of what they sent "
             "back. Very large orders are real wholesale purchases and are **kept**; in Phase 4 the customer "
             "features are log-transformed, which stops a handful of big buyers from dominating the scale.")

    rep.step(13)
    changed = 0
    for r in rows:
        cid = r["Customer ID"].strip()
        r["is_guest"] = int(cid == "")
        r["Customer ID"] = str(int(float(cid))) if cid else ""
        changed += r["is_guest"]
    track(13, "R7: blank Customer ID kept as a guest line (is_guest = 1)", len(rows), len(rows), changed)
    by_code = defaultdict(Counter)
    for r in rows:
        if r["Description"]:
            by_code[r["StockCode"]][r["Description"]] += 1
    filled = 0
    for r in rows:
        if not r["Description"]:
            best = by_code[r["StockCode"]].most_common(1)
            r["Description"] = best[0][0] if best else "Unknown"
            filled += 1
    track(13, "R8: blank Description filled with the most common description of the same stock code",
          len(rows), len(rows), filled)
    rep.table(["Column", "Missing after steps 14-17", "Treatment", "Why"], [
        ("Customer ID", changed, "kept, flagged is_guest = 1",
         "real sales (kept for revenue panels) but cannot be linked to a customer, so Phase 4 leaves them out of the "
         "customer table"),
        ("Description", filled, "filled from the same stock code", "the product is known from its code"),
        ("Others", 0, "-", "no blanks left"),
    ])

    rep.step(18)
    rep.table(["Column", "Kept for modelling", "Why"], [
        ("Invoice", "yes", "groups lines into purchases"), ("StockCode", "yes", "counts distinct products"),
        ("Description", "no", "free text naming the product; the code already identifies it"),
        ("Quantity, Price", "yes", "spend and basket size"), ("InvoiceDate", "yes (as day number)", "recency, tenure, label"),
        ("Customer ID", "yes", "one model row per customer"), ("Country", "yes", "categorical feature"),
    ])
    rep.text("Description is dropped from the data passed on to Phase 4 (it stays in the cleaned CSV used by the "
             "sales panels). The clean rows must then pass these checks:")
    checks = [
        ("price > 0 on every line", all(r["Price"] > 0 for r in rows)),
        ("quantity < 0 only on cancellations", all(r["Quantity"] > 0 or r["is_return"] for r in rows)),
        ("no non-product stock codes", not any(r["StockCode"] in NON_PRODUCT or VOUCHER.match(r["StockCode"]) for r in rows)),
        ("no duplicate lines", len({(r["Invoice"], r["StockCode"], r["Quantity"], r["day"], r["Price"], r["Customer ID"])
                                     for r in rows}) == len(rows)),
        ("dates inside Dec 2009 – Dec 2011", all(40148 <= r["day"] <= 40887 for r in rows)),
        ("no blank descriptions", all(r["Description"] for r in rows)),
    ]
    rep.table(["Validation rule", "Passed"], [(k, "yes" if v else "NO") for k, v in checks])
    if not all(v for _, v in checks):
        print("WARNING: a validation rule failed, see report")
    rep.table(["Step", "Rule", "Rows before", "Rows after", "Removed", "Values changed"], log)
    rep.kv([("Rows before cleaning", n0), ("Rows after cleaning", len(rows)),
            ("Removed", f"{n0 - len(rows):,} ({100 * (n0 - len(rows)) / n0:.1f}%)"),
            ("Customers (non-guest)", len({r['Customer ID'] for r in rows if r['Customer ID']})),
            ("Net revenue", f"£{sum(r['Quantity'] * r['Price'] for r in rows):,.0f}")])

    out = {
        "invoice": [r["Invoice"] for r in rows],
        "stock_code": [r["StockCode"] for r in rows],
        "customer_id": [r["Customer ID"] for r in rows],
        "country": [r["Country"] for r in rows],
        "quantity": np.array([r["Quantity"] for r in rows]),
        "price": np.array([r["Price"] for r in rows]),
        "day": np.array([r["day"] for r in rows]),
        "is_return": np.array([r["is_return"] for r in rows], dtype=np.int8),
        "is_guest": np.array([r["is_guest"] for r in rows], dtype=np.int8),
    }
    store.save(HERE, "clean", out)
    rep.save("phase03_cleaning.md")


if __name__ == "__main__":
    main()
