"""Online Retail II · Phase 1: Data Collection & Loading (steps 1 to 5).

  1  Dataset Collection   source, licence, citation
  2  Data Uploading       where the file sits in the project, size, checksum
  3  Data Loading         read both sheets of the Excel workbook
  4  Data Inspection      rows, columns, data types, size
  5  Data Understanding   what each column means and what we will predict

Output: reports/phase01_collection_loading.md, work/raw.pkl
Run: backend/.venv/Scripts/python.exe -I ml/pipelines/buy_again_online_retail/phase01_collection_loading.py   (about 2 minutes)
"""

from __future__ import annotations

import hashlib
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from pipelines.common import store  # noqa: E402

store.setup()
sys.path.insert(0, str(store.ML / "data_cleaning" / "online_retail"))
from xlsx_reader import iter_records  # noqa: E402

from pipelines.common.eda import infer_type, is_missing  # noqa: E402
from pipelines.common.report import PhaseReport  # noqa: E402

CANDIDATES = [store.ML / "datasets" / "raw" / "online+retail+ii" / "online_retail_II.xlsx",
              store.ML / "datasets" / "raw" / "online_retail_II.xlsx",
              store.ML / "datasets" / "raw" / "online_retail_II.xlsx"]
COLUMNS = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"]
DICTIONARY = [
    ("Invoice", "invoice number; a leading 'C' means a cancellation (return)", "grouping key", "defines a purchase (basket)"),
    ("StockCode", "product code; a few codes are postage, fees or adjustments", "cleaning", "used to drop non-products"),
    ("Description", "product name", "descriptive", "not used by the model"),
    ("Quantity", "units on the line; negative on cancellations", "input (aggregated)", "basket size, returns"),
    ("InvoiceDate", "date and time of the invoice (Excel serial number)", "input (aggregated) + target",
     "recency, tenure, and whether the customer comes back"),
    ("Price", "unit price in pounds sterling", "input (aggregated)", "spend"),
    ("Customer ID", "customer number; empty for guest checkouts", "grouping key", "one model row per customer"),
    ("Country", "customer's country", "input", "UK and overseas customers behave differently"),
]


def main() -> None:
    rep = PhaseReport(HERE, 1, "Online Retail II customer repeat purchase", "phase01_collection_loading.py")

    rep.step(1)
    rep.text("**Online Retail II** is published by the UCI Machine Learning Repository (Chen, 2019). It holds every "
             "invoice line of a UK online gift retailer from 1 December 2009 to 9 December 2011: about a million "
             "lines from roughly 5,900 customers in 43 countries.")
    rep.kv([("Source", "https://archive.ics.uci.edu/dataset/502/online+retail+ii"),
            ("Licence", "CC BY 4.0 (free to use with attribution)"),
            ("Citation", "Chen, D. (2019). Online Retail II. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D"),
            ("Why this dataset", "real transaction history of a fashion-adjacent web shop; it lets SAFWA learn "
                                 "which customers are likely to come back, and feeds the sales and geography "
                                 "panels of the admin console")])

    rep.step(2)
    path = next((p for p in CANDIDATES if p.exists()), None)
    if path is None:
        raise SystemExit("online_retail_II.xlsx not found; download it from the UCI page above into ml/datasets/raw/online+retail+ii/")
    raw_bytes = path.read_bytes()
    rep.kv([("File in project", str(path.relative_to(store.ROOT)).replace("\\", "/")),
            ("Format", "Excel workbook (.xlsx), two sheets: 2009-2010 and 2010-2011"),
            ("File size", f"{len(raw_bytes) / 1e6:.1f} MB"),
            ("SHA-256", hashlib.sha256(raw_bytes).hexdigest()[:16] + "…"),
            ("Kept out of git", "yes, ml/datasets/raw/ is in .gitignore")])

    rep.step(3)
    t0 = time.time()
    cols = {c: [] for c in COLUMNS}
    per_sheet = Counter()
    for part, rec in iter_records(path):
        per_sheet[part] += 1
        for c in COLUMNS:
            cols[c].append(rec.get(c, ""))
    n = len(cols["Invoice"])
    rep.text(f"Read {n:,} lines in {time.time() - t0:.0f} s. openpyxl and pandas are blocked on this machine, so the "
             "workbook is read with a small reader built on the standard library (`ml/data_cleaning/online_retail/xlsx_reader.py`: "
             "an .xlsx file is a zip of XML sheets). The data is kept column by column to save memory.")
    rep.table(["Sheet", "Lines"], [(f"sheet {i + 1} ({p.rsplit('/', 1)[-1]})", c) for i, (p, c) in enumerate(per_sheet.items())])

    rep.step(4)
    size = store.save(HERE, "raw", cols).stat().st_size
    rep.kv([("Rows (invoice lines)", n), ("Columns", len(COLUMNS)), ("Pickled size", f"{size / 1e6:.1f} MB")])
    rows = []
    for c in COLUMNS:
        vals = cols[c]
        present = [v for v in vals if not is_missing(v)]
        rows.append((c, infer_type(vals[:50000]), len(present), n - len(present), len(set(present)), str(present[0])[:40]))
    rep.table(["Column", "Looks like", "Non-empty", "Empty", "Distinct values", "Example"], rows)
    rep.text("Everything arrives as text from the XML; dates are Excel serial numbers (days since 1899-12-30). "
             "Phase 3 converts the types.")

    rep.step(5)
    rep.table(["Column", "Meaning", "Role", "Why"], DICTIONARY)
    rep.text("**Task.** The data has no ready-made label, so one is defined from the dates: take a **cutoff date**, "
             "describe each customer only by what they did *before* it (how recently, how often, how much, returns, "
             "country...), and predict **whether they buy again in the 90 days after it**. This is binary "
             "classification and a standard customer-retention problem: the shop can send a voucher to customers "
             "predicted not to return. Phase 4 builds the customer table and the label.")

    rep.save("phase01_collection_loading.md")


if __name__ == "__main__":
    main()
