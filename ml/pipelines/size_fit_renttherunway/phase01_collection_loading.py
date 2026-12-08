"""RentTheRunway · Phase 1: Data Collection & Loading (steps 1 to 5).

  1  Dataset Collection   where the data comes from, licence, citation
  2  Data Uploading       where the file sits in the project, size, checksum
  3  Data Loading         read the JSON-lines file into memory
  4  Data Inspection      rows, columns, data types, size
  5  Data Understanding   what each column means; inputs vs target

Output: reports/phase01_collection_loading.md, work/raw.pkl

Run: backend/.venv/Scripts/python.exe -I ml/pipelines/size_fit_renttherunway/phase01_collection_loading.py
"""

from __future__ import annotations

import gzip
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from pipelines.common import store  # noqa: E402

store.setup()
from common import fit_data as fd  # noqa: E402
from pipelines.common.eda import infer_type, is_missing  # noqa: E402
from pipelines.common.report import PhaseReport  # noqa: E402

DICTIONARY = [
    # column, meaning, role, reason
    ("fit", "customer's verdict after the rental: small, fit or large", "TARGET", "what we predict"),
    ("weight", "customer weight, text such as '137lbs'", "input", "body size"),
    ("height", "customer height, text such as 5' 8\"", "input", "body size"),
    ("bust size", "band and cup, text such as '34d'", "input", "body size"),
    ("body type", "self-described shape (hourglass, athletic, ...)", "input", "body shape"),
    ("age", "customer age", "input", "body changes with age"),
    ("size", "numeric size the customer rented", "input", "the size choice being judged"),
    ("category", "garment type (dress, gown, sheath, ...)", "input", "garments run differently"),
    ("rented for", "occasion (wedding, party, work, ...)", "input", "occasion affects how fit is judged"),
    ("rating", "1-10 score given after the rental", "excluded", "only known after the rental: leakage"),
    ("review_text", "free-text review after the rental", "excluded (used by the sentiment model)", "only known after the rental: leakage"),
    ("review_summary", "review headline", "excluded", "only known after the rental"),
    ("review_date", "date of the review", "excluded", "not a property of body or garment"),
    ("user_id", "customer id", "excluded", "an id, not a feature; would let the model memorise people"),
    ("item_id", "garment id", "excluded", "an id; 'category' carries the garment information"),
]


def main() -> None:
    rep = PhaseReport(HERE, 1, "RentTheRunway clothing fit", "phase01_collection_loading.py")

    rep.step(1)
    rep.text("The dataset was published by the UCSD McAuley Lab with the paper *Decomposing fit semantics for "
             "product size recommendation in metric spaces* (Misra, Wan and McAuley, RecSys 2018) and is mirrored "
             "on Kaggle as **Clothing Fit Dataset for Size Recommendation**. Each record is one rental on "
             "RentTheRunway with the renter's body measurements, the size rented and whether it fitted.")
    rep.kv([("Source", "https://cseweb.ucsd.edu/~jmcauley/datasets.html#clothing_fit"),
            ("Mirror", "https://www.kaggle.com/datasets/rmisra/clothing-fit-dataset-for-size-recommendation"),
            ("Licence / use", "academic research; cite the paper above"),
            ("Why this dataset", "it records the outcome we want to predict (did the size fit) with the body "
                                 "measurements a shopper can type into the Size Advisor")])

    rep.step(2)
    path = (store.ROOT / fd.resolve_data_path()).resolve()
    raw_bytes = path.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    rep.kv([("File in project", str(path.relative_to(store.ROOT)).replace("\\", "/")),
            ("Format", "JSON lines, one rental per line" + (" (gzip)" if path.suffix == ".gz" else "")),
            ("File size", f"{len(raw_bytes) / 1e6:.1f} MB"),
            ("SHA-256", digest[:16] + "…"),
            ("Kept out of git", "yes, ml/datasets/raw/ is in .gitignore (licence and size)")])

    rep.step(3)
    t0 = time.time()
    text = gzip.decompress(raw_bytes).decode("utf-8") if path.suffix == ".gz" else raw_bytes.decode("utf-8")
    raw = [json.loads(line) for line in text.splitlines() if line.strip()]
    rep.text(f"Read {len(raw):,} records in {time.time() - t0:.1f} s with the standard `json` module. "
             "(Pandas is blocked by Windows Application Control on this machine, so each line is parsed into "
             "a Python dict; later phases turn the columns into NumPy arrays.)")

    rep.step(4)
    cols = sorted({k for r in raw for k in r}, key=lambda c: [d[0] for d in DICTIONARY].index(c)
                  if c in [d[0] for d in DICTIONARY] else 99)
    columns = {c: [r.get(c) for r in raw] for c in cols}
    rep.kv([("Rows", len(raw)), ("Columns", len(cols)),
            ("Size in memory (pickled)", f"{len(store.save(HERE, 'raw', raw).read_bytes()) / 1e6:.1f} MB")])
    rows = []
    for c in cols:
        vals = columns[c]
        present = [v for v in vals if not is_missing(v)]
        rows.append((c, infer_type(vals), len(present), len(vals) - len(present), len(set(map(str, present))),
                     str(present[0])[:40] if present else ""))
    rep.table(["Column", "Stored as", "Non-empty", "Empty", "Distinct values", "Example"], rows)
    rep.text("Every measurement arrives as **text** ('137lbs', 5' 8\", '34d'); Phase 3 converts them to numbers.")

    rep.step(5)
    rep.table(["Column", "Meaning", "Role", "Why"], DICTIONARY)
    labels = Counter(r.get("fit") for r in raw)
    rep.text("**Task:** multi-class classification. Given a shopper's body measurements and the size and garment "
             "they are considering, predict whether it will be **small, fit or large**.")
    rep.table(["Target class", "Rentals", "Share"], [(k, v, f"{100 * v / len(raw):.1f}%") for k, v in labels.most_common()])
    rep.text("The classes are imbalanced (most rentals fit), which Phase 4 (step 24) and the choice of metric "
             "(macro F1, Phase 8) have to account for.")

    rep.save("phase01_collection_loading.md")


if __name__ == "__main__":
    main()
