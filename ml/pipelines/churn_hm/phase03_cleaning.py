"""H&M · Phase 3: Data Cleaning (steps 13 to 18).

 13  Handle Missing Values       FN / Active blanks -> 0, status / newsletter -> category, age -> median + flag
 14  Remove Duplicates           duplicate ids; identical same-day lines merged into a quantity
 15  Handle Outliers             impossible prices per product type; price <= 0; age range
 16  Fix Data Types              text -> dates, floats, integer customer index
 17  Correct Inconsistent Data   'None' vs 'NONE', placeholder labels, unknown keys
 18  Remove Irrelevant Features  postal code, numeric code columns that repeat a name

The 3.5 GB of raw files are cleaned by the full-data script ml/data_cleaning/hm/step2_clean.py
(it streams every row; plain Python cannot hold 31.8 million rows in memory). This phase
  (a) runs that script if its output is missing,
  (b) reports each of its rules under the step it belongs to, with the row counts it logged, and
  (c) independently re-reads the cleaned files and checks the rules really hold.
Output: reports/phase03_cleaning.md, work/clean.pkl
Run: backend/.venv/Scripts/python.exe -I ml/pipelines/churn_hm/phase03_cleaning.py   (about 3 minutes)
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from pipelines.common import store  # noqa: E402

store.setup()
from pipelines.common.report import PhaseReport  # noqa: E402

PRE = store.ML / "data_cleaning"
CLEAN = store.ML / "datasets" / "cleaned" / "hm"
FILES = {"customers": CLEAN / "hm_customers_clean.csv", "articles": CLEAN / "hm_articles_clean.csv",
         "transactions": CLEAN / "hm_transactions_clean.csv"}
STEP_OF = {"C1": 14, "C2": 13, "C3": 13, "C4": 17, "C5": 13, "C6": 18, "C7": 16,
           "A1": 14, "A2": 18, "A3": 17, "A4": 13, "A5": 18,
           "T1": 13, "T2": 15, "T3": 17, "T4": 15, "T5": 14, "T6": 16}
WHY = {
    13: "Blanks are filled where the blank has a known meaning, and flagged where it does not, so no customer is "
        "lost. FN / Active only ever hold 1, so a blank is 'no' (0), not 'unknown'. Missing age gets the median, plus "
        "an `age_missing` flag so the model can tell a real 32-year-old from a filled-in one.",
    14: "Ids are unique. Identical lines on the same day are the same item bought more than once (the file has no "
        "quantity column), so they are **merged** into one line with a quantity instead of being deleted.",
    15: "Price outliers are judged against their own product type (log price, 3×IQR), so expensive coats stay and "
        "only prices impossible for that kind of product go. No price is ≤ 0 and every age is 16 to 99.",
    16: "Dates become real dates (and a week_start for weekly totals), prices floats, and the 64-character customer "
        "hash an integer index (the mapping is saved), which cuts memory and file size by about 60%.",
    17: "The same meaning written two ways is unified, placeholder labels become 'Unknown', and transactions must "
        "point at a known article and customer.",
    18: "Columns with no predictive meaning or that only repeat another column are dropped; a few useful groupings "
        "(store category, segment) are added for the storefront.",
}


def stream_check(path: Path) -> dict:
    out = {"rows": 0, "blank": 0, "price_le_0": 0, "qty_lt_1": 0, "units": 0, "min_date": "9999", "max_date": "0",
           "dups": 0}
    last_key, seen_day = None, set()
    with open(path, encoding="utf-8", newline="") as f:
        rd = csv.reader(f)
        h = next(rd)
        i_d, i_c, i_a, i_p, i_s, i_q = (h.index(c) for c in ("t_dat", "customer_idx", "article_id", "price",
                                                             "sales_channel_id", "quantity"))
        for r in rd:
            out["rows"] += 1
            if any(v == "" for v in r):
                out["blank"] += 1
            if float(r[i_p]) <= 0:
                out["price_le_0"] += 1
            q = int(r[i_q])
            out["units"] += q
            if q < 1:
                out["qty_lt_1"] += 1
            d = r[i_d]
            if d < out["min_date"]:
                out["min_date"] = d
            if d > out["max_date"]:
                out["max_date"] = d
            if d != last_key:  # file is in date order: check duplicates within each day
                seen_day, last_key = set(), d
            k = (r[i_c], r[i_a], r[i_p], r[i_s])
            if k in seen_day:
                out["dups"] += 1
            seen_day.add(k)
    out["header"] = h
    return out


def main() -> None:
    rep = PhaseReport(HERE, 3, "H&M customer churn", "phase03_cleaning.py")
    if not all(p.exists() for p in FILES.values()):
        print("cleaned files missing: running ml/data_cleaning/hm/step2_clean.py (about 15 minutes)")
        subprocess.run([sys.executable, "-I", str(PRE / "step2_clean.py")], check=True, cwd=PRE)
    log = json.loads((PRE / "reports" / "hm_02_cleaning_log.json").read_text(encoding="utf-8"))["steps"]
    by_step = {s: [r for r in log if STEP_OF[r["rule"]] == s] for s in range(13, 19)}

    for s in range(13, 19):
        rep.step(s)
        rep.text(WHY[s])
        rep.table(["Rule", "Table", "What it does", "Rows before", "Rows after", "Values changed"],
                  [(r["rule"], r["table"], r["description"], r["rows_before"], r["rows_after"], r["values_changed"])
                   for r in by_step[s]])
        if s == 15:
            ex = next(r for r in log if r["rule"] == "T4").get("examples", [])
            rep.table(["Example removed", "Product type", "Price", "Allowed range"],
                      [(e["article_id"], e["product_type"], f"{float(e['price']):.4f}",
                        f"{e['fence_low']:.4f} to {e['fence_high']:.4f}") for e in ex])

    # ---------------------------------------------------------- independent validation
    rep.section("Validation of the cleaned files", after_step=18)
    t0 = time.time()
    with open(FILES["customers"], encoding="utf-8", newline="") as f:
        cu = list(csv.DictReader(f))
    with open(FILES["articles"], encoding="utf-8", newline="") as f:
        ar = list(csv.DictReader(f))
    tx = stream_check(FILES["transactions"])
    ages = [float(r["age"]) for r in cu]
    t5 = next(r for r in log if r["rule"] == "T5")
    t4 = next(r for r in log if r["rule"] == "T4")
    checks = [
        ("customers: no blank values", sum(any(v == "" for v in r.values()) for r in cu) == 0),
        ("customers: one row per customer_idx", len({r["customer_idx"] for r in cu}) == len(cu)),
        ("customers: FN and active are 0/1", {r["fn"] for r in cu} | {r["active"] for r in cu} <= {"0", "1"}),
        ("customers: one spelling for 'no newsletter'", "None" not in {r["fashion_news_frequency"] for r in cu}),
        ("customers: every age between 16 and 99", min(ages) >= 16 and max(ages) <= 99),
        ("customers: postal_code removed", "postal_code" not in cu[0]),
        ("articles: one row per article_id", len({r["article_id"] for r in ar}) == len(ar)),
        ("articles: no blank labels (except empty descriptions)",
         sum(any(v == "" for k, v in r.items() if k != "detail_desc") for r in ar) == 0),
        ("transactions: no blank values", tx["blank"] == 0),
        ("transactions: every price > 0", tx["price_le_0"] == 0),
        ("transactions: every quantity ≥ 1", tx["qty_lt_1"] == 0),
        ("transactions: no identical lines left on a day", tx["dups"] == 0),
        ("transactions: line count matches the log", tx["rows"] == t5["rows_after"]),
        ("transactions: units = raw rows − price outliers", tx["units"] == t4["rows_after"]),
    ]
    rep.table(["Validation rule (re-read from the cleaned files)", "Passed"], [(k, "yes" if v else "NO") for k, v in checks])
    rep.kv([("Customers", len(cu)), ("Articles", len(ar)), ("Transaction lines", tx["rows"]),
            ("Units sold (sum of quantity)", tx["units"]), ("Date range", f"{tx['min_date']} to {tx['max_date']}"),
            ("Validation time", f"{time.time() - t0:.0f} s")])
    rep.text(f"Overall: {log[12]['rows_before']:,} raw transaction rows → {t4['rows_removed']:,} impossible prices "
             f"removed ({100 * t4['rows_removed'] / log[12]['rows_before']:.2f}%) → {t5['rows_removed']:,} repeated "
             f"lines merged into quantities → **{tx['rows']:,} clean lines**. No customer or article was dropped.")
    bad = [k for k, v in checks if not v]
    if bad:
        raise SystemExit("validation failed: " + "; ".join(bad))
    store.save(HERE, "clean", {"files": {k: str(v) for k, v in FILES.items()}, "checks": checks, "tx": tx,
                               "n_customers": len(cu), "n_articles": len(ar),
                               "club": Counter(r["club_member_status"] for r in cu)})
    rep.save("phase03_cleaning.md")


if __name__ == "__main__":
    main()
