"""H&M · Phase 1: Data Collection & Loading (steps 1 to 5).

  1  Dataset Collection   the Kaggle competition data, licence
  2  Data Uploading       the three files in the project, sizes, checksums
  3  Data Loading         stream all 31.8 million transactions; load customers and articles
  4  Data Inspection      rows, columns, types
  5  Data Understanding   what each column means and what we predict

Output: reports/phase01_collection_loading.md, work/raw.pkl
        (customers and articles in full; every 25th transaction as the EDA sample)
Run: backend/.venv/Scripts/python.exe -I ml/pipelines/churn_hm/phase01_collection_loading.py   (about 3 minutes)
"""

from __future__ import annotations

import csv
import hashlib
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from pipelines.common import store  # noqa: E402

store.setup()
sys.path.insert(0, str(store.ML / "data_cleaning" / "hm"))
from hm_common import raw_file  # noqa: E402

from pipelines.common.eda import infer_type  # noqa: E402
from pipelines.common.report import PhaseReport  # noqa: E402

SAMPLE_EVERY = 25
CUST_COLS = ["FN", "Active", "club_member_status", "fashion_news_frequency", "age"]
DICT = [
    ("transactions", "t_dat", "purchase date", "time: recency, tenure, the label window"),
    ("transactions", "customer_id", "who bought (64-character hash)", "key to customers"),
    ("transactions", "article_id", "what was bought", "key to articles"),
    ("transactions", "price", "price paid, scaled by H&M (not in a currency)", "spend features"),
    ("transactions", "sales_channel_id", "1 = store, 2 = online", "online share"),
    ("customers", "age", "customer age", "input"),
    ("customers", "FN / Active", "subscribed to Fashion News / active flag", "input"),
    ("customers", "club_member_status", "ACTIVE, PRE-CREATE, LEFT CLUB", "input"),
    ("customers", "fashion_news_frequency", "NONE, Regularly, Monthly", "input"),
    ("customers", "postal_code", "hashed postal code", "dropped: ~350k values, no meaning"),
    ("articles", "product / colour / section names", "25 descriptive columns", "category and segment of purchases"),
]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    rep = PhaseReport(HERE, 1, "H&M customer churn", "phase01_collection_loading.py")

    rep.step(1)
    rep.text("**H&M Personalized Fashion Recommendations** is the data of a 2022 Kaggle competition released by "
             "H&M Group: two years of real purchase history (September 2018 to September 2020) of 1.37 million "
             "customers, with customer and product details. It is the largest and most realistic fashion "
             "e-commerce dataset available, which is why SAFWA's customer models are built on it.")
    rep.kv([("Source", "https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data"),
            ("Licence", "competition data, for non-commercial research and education (Kaggle competition rules)"),
            ("Files", "transactions_train.csv, customers.csv, articles.csv (+ images, not used)")])

    rep.step(2)
    files = {n: raw_file(n) for n in ("transactions_train.csv", "customers.csv", "articles.csv")}
    rows = []
    for n, p in files.items():
        z = p.parent.parent / (n + ".zip") if p.parent.name == n else p.with_suffix(".csv.zip")
        rows.append((n, str(p.relative_to(store.ROOT)).replace("\\", "/"), f"{p.stat().st_size / 1e6:,.0f} MB",
                     sha(z)[:16] + "… (zip)" if z.exists() else sha(p)[:16] + "…"))
    rep.table(["File", "Path", "Size", "SHA-256"], rows)
    rep.text("The files are kept out of git (ml/datasets/raw/ is in .gitignore): 3.5 GB unzipped, and the licence does "
             "not allow redistribution.")

    rep.step(3)
    t0 = time.time()
    cust, dup_ids, postal = {c: [] for c in CUST_COLS}, 0, set()
    seen = set()
    with open(files["customers.csv"], encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        cust_header = rd.fieldnames
        for r in rd:
            k = r["customer_id"][:20]
            dup_ids += k in seen
            seen.add(k)
            postal.add(r["postal_code"][:16])
            for c in CUST_COLS:
                cust[c].append(r[c])
    del seen
    with open(files["articles.csv"], encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        art_header = rd.fieldnames
        articles = list(rd)
    t_cust = time.time() - t0
    t0 = time.time()
    tx = {"t_dat": [], "customer": [], "article_id": [], "price": [], "sales_channel_id": []}
    n_tx = 0
    with open(files["transactions_train.csv"], encoding="utf-8", newline="") as f:
        rd = csv.reader(f)
        tx_header = next(rd)
        for row in rd:
            if n_tx % SAMPLE_EVERY == 0:
                tx["t_dat"].append(row[0])
                tx["customer"].append(row[1][:16])
                tx["article_id"].append(row[2])
                tx["price"].append(row[3])
                tx["sales_channel_id"].append(row[4])
            n_tx += 1
    t_tx = time.time() - t0
    rep.text(f"Customers ({len(cust['age']):,} rows) and articles ({len(articles):,}) were read in full in "
             f"{t_cust:.0f} s. The transactions file is too large to hold in memory with plain Python, so it was "
             f"**streamed** line by line ({n_tx:,} rows in {t_tx:.0f} s) and every {SAMPLE_EVERY}th row kept as a "
             f"systematic sample ({len(tx['t_dat']):,} rows) for exploration. Full-data counts that need every row "
             "(duplicates, outliers) come from the full passes of `ml/data_cleaning/hm/step1_profile_raw.py` and "
             "`step2_clean.py`, which Phase 3 runs.")

    rep.step(4)
    rep.table(["File", "Rows", "Columns", "Column names"], [
        ("transactions_train.csv", n_tx, len(tx_header), ", ".join(tx_header)),
        ("customers.csv", len(cust["age"]), len(cust_header), ", ".join(cust_header)),
        ("articles.csv", len(articles), len(art_header), ", ".join(art_header[:8]) + f", … ({len(art_header)} in all)")])
    rep.table(["Transactions column", "Looks like", "Example"],
              [(c, infer_type(tx[k][:20000]), tx[k][0]) for c, k in zip(tx_header, ["t_dat", "customer", "article_id", "price", "sales_channel_id"])])
    rep.table(["Customers column", "Looks like", "Example", "Distinct values"],
              [(c, infer_type(cust[c][:20000]), cust[c][0], len(set(cust[c]))) for c in CUST_COLS]
              + [("postal_code", "text (hash)", "…", len(postal))])
    rep.text(f"Customer ids: {dup_ids} duplicates among the first 20 characters. Everything is text in the CSV; "
             "dates are ISO strings and prices are small decimals (H&M scaled them so the real currency is hidden).")

    rep.step(5)
    rep.table(["File", "Column", "Meaning", "Use"], DICT)
    rep.text("**Task.** Churn prediction. At a cutoff date, describe each customer only by their purchases "
             "*before* it, and predict whether they **buy again in the next 30 days**. Customers predicted not to "
             "come back are the ones a retention campaign (a voucher, an e-mail) should target. Binary "
             "classification; the label is built in Phase 4 from the dates.")
    by_ch = Counter(tx["sales_channel_id"])
    rep.table(["Sales channel (sample)", "Rows"], [("1 (store)", by_ch.get("1", 0)), ("2 (online)", by_ch.get("2", 0))])
    store.save(HERE, "raw", {"customers": cust, "articles": articles, "tx_sample": tx, "n_tx": n_tx,
                             "sample_every": SAMPLE_EVERY, "n_postal": len(postal), "dup_customer_ids": dup_ids,
                             "headers": {"tx": tx_header, "customers": cust_header, "articles": art_header}})
    rep.save("phase01_collection_loading.md")


if __name__ == "__main__":
    main()
