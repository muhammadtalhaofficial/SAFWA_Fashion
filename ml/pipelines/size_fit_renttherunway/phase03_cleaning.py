"""RentTheRunway · Phase 3: Data Cleaning (steps 13 to 18).

 13  Handle Missing Values      drop rows without a target; keep blank inputs for imputation
 14  Remove Duplicates          exact copies and repeated rentals
 15  Handle Outliers            impossible values cleared, real extremes kept
 16  Fix Data Types             text measurements to numbers
 17  Correct Inconsistent Data  one spelling per category, occasion and cup size
 18  Remove Irrelevant Features ids, post-rental fields; then rows that became identical

Output: reports/phase03_cleaning.md, work/clean.pkl, work/label_maps.pkl
Run: backend/.venv/Scripts/python.exe -I ml/pipelines/size_fit_renttherunway/phase03_cleaning.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from pipelines.common import store  # noqa: E402

store.setup()
from common import fit_data as fd  # noqa: E402
from pipelines.common.eda import is_missing  # noqa: E402
from pipelines.common.report import PhaseReport  # noqa: E402

# Step 17 mappings. Saved with the model (Phase 11) and applied by the backend to
# shopper input, so training and serving see the same labels.
CATEGORY_MAP = {"culottes": "culotte", "leggings": "legging", "pants": "pant", "skirts": "skirt",
                "trousers": "trouser", "tee": "t-shirt", "kaftan": "caftan", "sweatershirt": "sweatshirt"}
OCCASION_MAP = {"party: cocktail": "party"}
CUP_MAP = {"d+": "dd", "ddd/e": "ddd"}  # 'd+' = above D, the next step is DD; 'ddd/e' is the DDD/E cup
KEEP = ["weight_lbs", "height_in", "age", "size", "bust_band", "bust_cup", "body_type", "category", "rented_for", "fit"]
DROP = {"user_id": "identifier", "item_id": "identifier", "rating": "known only after the rental (leakage)",
        "review_text": "known only after the rental (leakage); used by the sentiment model instead",
        "review_summary": "known only after the rental", "review_date": "not a property of body or garment"}


def main() -> None:
    raw = store.load(HERE, "raw")
    rep = PhaseReport(HERE, 3, "RentTheRunway clothing fit", "phase03_cleaning.py")
    log = [("Raw data", len(raw))]

    rep.step(13)
    before = len(raw)
    rows = [dict(r) for r in raw if fd._cat(r.get("fit")) in fd.CLASSES]
    rep.text(f"**Target missing:** {before - len(rows):,} rows dropped (a row without the outcome cannot be used "
             "for training or testing).")
    blanks = Counter(k for r in rows for k in ["weight", "height", "bust size", "body type", "age", "rented for"]
                     if is_missing(r.get(k)))
    rep.table(["Input", "Blank rows", "Decision"], [
        (k, v, "keep the row; blank number filled with the **training split's median** in Phase 5"
         if k in ("weight", "height", "age", "bust size") else "keep the row; blank goes to an 'other / missing' category")
        for k, v in blanks.most_common()])
    rep.text("Inputs are **not** filled here on purpose: a fill value computed on all rows would leak information "
             "from the future test rows into training. Phase 4 defines the imputer and Phase 5 fits it on the "
             "training split only. Phase 2 showed that blank rows have the same outcome mix as the rest, so "
             "dropping them would only throw data away.")
    for r in rows:
        for k in ("weight", "height", "bust size", "body type", "age", "rented for"):
            if is_missing(r.get(k)):
                r[k] = None
    log.append(("13 · rows without target removed", len(rows)))

    rep.step(14)
    seen, kept = set(), []
    for r in rows:
        key = json.dumps(r, sort_keys=True)
        if key not in seen:
            seen.add(key)
            kept.append(r)
    exact = len(rows) - len(kept)
    rows = kept
    seen, kept = set(), []
    for r in rows:
        key = (r.get("user_id"), r.get("item_id"), r.get("review_date"))
        if key not in seen:
            seen.add(key)
            kept.append(r)
    same = len(rows) - len(kept)
    rows = kept
    rep.table(["Duplicate type", "Removed"], [("Exact copies (every column equal)", exact),
                                              ("Same user, item and review date (one rental entered twice)", same)])
    rep.text("A third kind, different rentals that are identical on every model input, only becomes visible once "
             "ids are removed; step 18 handles it.")
    log.append(("14 · duplicates removed", len(rows)))

    rep.step(15)
    cleared = Counter()
    for r in rows:
        for field, parse, key in [("weight", fd._parse_weight, "weight_lbs"), ("height", fd._parse_height, "height_in"),
                                  ("age", fd._num, "age"), ("size", fd._num, "size")]:
            v = parse(r.get(field)) if r.get(field) is not None else None
            if v is not None and fd._bound(key, v) is None:
                cleared[key] += 1
                r[field] = None
        band, _ = fd._parse_bust(r.get("bust size"))
        if band is not None and fd._bound("bust_band", band) is None:
            cleared["bust_band"] += 1
            r["bust size"] = None
    rep.table(["Feature", "Plausible range", "Values cleared"],
              [(k, f"{lo} to {hi}", cleared.get(k, 0)) for k, (lo, hi) in fd.BOUNDS.items() if k != "bmi"])
    rep.text("Only physically impossible values are treated as errors (age 0 to 5 or over 99, adults under 70 lb). "
             "They are cleared to blank and later imputed, so the rest of each row is kept. Values outside the IQR "
             "fence in Phase 2 are real tall, heavy or petite customers and are **kept**: removing them would make "
             "the model worst exactly for the shoppers who most need size advice. Tree models are insensitive to "
             "them and linear models see them after standard scaling (Phase 4).")
    log.append(("15 · outliers cleared (no rows removed)", len(rows)))

    rep.step(16)
    typed = []
    for r in rows:
        band, cup = fd._parse_bust(r.get("bust size"))
        typed.append({**r, "weight_lbs": fd._parse_weight(r.get("weight")), "height_in": fd._parse_height(r.get("height")),
                      "age": fd._num(r.get("age")), "size": fd._num(r.get("size")), "bust_band": band, "bust_cup": cup})
    rows = typed
    rep.table(["Raw column", "Raw example", "Converted to", "New column", "Example"], [
        ("weight", "'137lbs'", "float (pounds)", "weight_lbs", rows[0]["weight_lbs"]),
        ("height", "5' 8\"", "float (inches)", "height_in", rows[0]["height_in"]),
        ("bust size", "'34d'", "int band + text cup", "bust_band, bust_cup", f"{rows[0]['bust_band']}, {rows[0]['bust_cup']}"),
        ("age", "'28'", "float", "age", rows[0]["age"]),
        ("size", "14", "float", "size", rows[0]["size"]),
    ])
    log.append(("16 · types fixed", len(rows)))

    rep.step(17)
    changes = Counter()
    for r in rows:
        for field in ("body type", "category", "rented for", "fit"):
            r[field] = fd._cat(r.get(field))
        if r["category"] in CATEGORY_MAP:
            changes[f"category '{r['category']}' → '{CATEGORY_MAP[r['category']]}'"] += 1
            r["category"] = CATEGORY_MAP[r["category"]]
        if r["rented for"] in OCCASION_MAP:
            changes[f"rented for '{r['rented for']}' → '{OCCASION_MAP[r['rented for']]}'"] += 1
            r["rented for"] = OCCASION_MAP[r["rented for"]]
        if r["bust_cup"] in CUP_MAP:
            changes[f"cup '{r['bust_cup']}' → '{CUP_MAP[r['bust_cup']]}'"] += 1
            r["bust_cup"] = CUP_MAP[r["bust_cup"]]
    rep.text("Text labels are lower-cased and trimmed, then spelling variants are merged:")
    rep.table(["Change", "Rows"], changes.most_common())
    rep.text("Without this, 'pant' and 'pants' would be learned as different garments, and the cups 'd+' and "
             "'ddd/e' (6,558 rows) had no place on the cup scale and silently became unknown.")
    store.save(HERE, "label_maps", {"category": CATEGORY_MAP, "rented_for": OCCASION_MAP, "bust_cup": CUP_MAP})
    log.append(("17 · labels made consistent", len(rows)))

    rep.step(18)
    rep.table(["Removed column", "Reason"], list(DROP.items()) + [
        ("weight, height, bust size (text)", "replaced by the numeric columns from step 16")])
    clean = [{"weight_lbs": r["weight_lbs"], "height_in": r["height_in"], "age": r["age"], "size": r["size"],
              "bust_band": r["bust_band"], "bust_cup": r["bust_cup"], "body_type": r["body type"],
              "category": r["category"], "rented_for": r["rented for"], "fit": r["fit"]} for r in rows]
    seen, kept = set(), []
    for r in clean:
        key = tuple(r[k] for k in KEEP)
        if key not in seen:
            seen.add(key)
            kept.append(r)
    rep.text(f"With ids and dates gone, {len(clean) - len(kept):,} rows are identical to another row on every "
             "remaining column (same measurements, size, garment, occasion and outcome). One copy of each is kept so "
             "the same example cannot appear in both the training and the test split, which would make test scores "
             "look better than they are.")
    clean = kept
    log.append(("18 · irrelevant columns removed, then identical rows", len(clean)))

    rep.section("Summary of Phase 3")
    rep.table(["After", "Rows"], log)
    rep.table(["Clean column", "Type", "Blank"],
              [(k, type(next((r[k] for r in clean if r[k] is not None), "")).__name__, sum(1 for r in clean if r[k] is None))
               for k in KEEP])
    labels = Counter(r["fit"] for r in clean)
    rep.text("Target after cleaning: " + ", ".join(f"{k} {v:,} ({100 * v / len(clean):.1f}%)" for k, v in labels.most_common()))
    store.save(HERE, "clean", clean)
    rep.save("phase03_cleaning.md")


if __name__ == "__main__":
    main()
