"""RentTheRunway clothing-fit data: what the raw file looks like, what cleaning does.

The cleaning itself lives in ml/common/fit_data.py (used by every fit model) and in
ml/models/review_sentiment/train.py (review text). This script changes nothing: it measures the
raw rows, runs the same cleaning, measures again and writes the comparison.

Outputs
  ml/data_cleaning/renttherunway/reports/rtr_profile.json
  ml/data_cleaning/renttherunway/reports/RTR_BEFORE_AFTER.md

Run:  backend/.venv/Scripts/python.exe -I ml/data_cleaning/renttherunway/before_after_report.py
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "ml"))
from common import fit_data as fd  # noqa: E402

REPORTS = HERE / "reports"
RAW_FIELDS = ["fit", "user_id", "bust size", "item_id", "weight", "rating", "rented for", "review_text",
              "body type", "review_summary", "category", "height", "size", "age", "review_date"]
NUMERIC = {  # raw field -> (parser, bound key)
    "weight": (fd._parse_weight, "weight_lbs"),
    "height": (fd._parse_height, "height_in"),
    "age": (fd._num, "age"),
    "size": (fd._num, "size"),
}


def blank(v) -> bool:
    return v is None or (isinstance(v, str) and v.strip() == "")


def main() -> None:
    raw = fd.load_raw()
    n = len(raw)
    print(f"{n:,} raw rows")

    missing = {f: sum(1 for r in raw if blank(r.get(f))) for f in RAW_FIELDS}
    exact_dup = n - len({json.dumps(r, sort_keys=True) for r in raw})
    labels = Counter(fd._cat(r.get("fit")) for r in raw)

    # Present but unusable numbers: unparseable text, or parsed but outside the plausible range.
    unusable = {}
    for field, (parse, key) in NUMERIC.items():
        lo, hi = fd.BOUNDS[key]
        bad_text = out_of_range = 0
        examples = Counter()
        for r in raw:
            v = r.get(field)
            if blank(v):
                continue
            x = parse(v)
            if x is None:
                bad_text += 1
                examples[str(v)] += 1
            elif not lo <= x <= hi:
                out_of_range += 1
                examples[str(v)] += 1
        unusable[field] = {"unparseable": bad_text, "out_of_range": out_of_range, "range": [lo, hi],
                           "examples": [e for e, _ in examples.most_common(5)]}
    bust_bad = sum(1 for r in raw if not blank(r.get("bust size")) and fd._parse_bust(r.get("bust size"))[0] is None)

    clean = fd.clean(raw)
    labelled = [r for r in raw if fd._cat(r.get("fit")) in fd.CLASSES]
    feature_dups = len(labelled) - len(clean)
    after_missing = {k: sum(1 for r in clean if r[k] is None)
                     for k in ["weight_lbs", "height_in", "bmi", "age", "size", "bust_band", "cup_num",
                               "body_type", "category", "rented_for", "bust_cup"]}
    after_labels = Counter(r[fd.TARGET] for r in clean)

    # Sentiment uses the review text + rating of every raw row.
    no_rating = sum(1 for r in raw if blank(r.get("rating")))
    no_text = sum(1 for r in raw if blank(r.get("review_text")))
    usable_reviews = sum(1 for r in raw if not blank(r.get("rating")) and not blank(r.get("review_text")))

    generated = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    prof = {
        "generated": generated,
        "raw": {"rows": n, "missing": missing, "exact_duplicate_rows": exact_dup, "fit_labels": dict(labels),
                "unusable_numbers": unusable, "unparseable_bust": bust_bad},
        "fit_models": {"rows": len(clean), "removed_no_label": n - len(labelled),
                       "removed_identical_rows": feature_dups, "missing_after": after_missing,
                       "fit_labels": dict(after_labels)},
        "sentiment": {"no_rating": no_rating, "no_review_text": no_text, "reviews_used": usable_reviews},
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "rtr_profile.json").write_text(json.dumps(prof, indent=2), encoding="utf-8")

    pct = lambda a: f"{a:,} ({100 * a / n:.1f}%)"  # noqa: E731
    L = [
        "# RentTheRunway clothing-fit data: before and after cleaning",
        "",
        f"Generated {generated} by [`before_after_report.py`](../before_after_report.py).",
        "Cleaning code: [`ml/common/fit_data.py`](../../../common/fit_data.py) (fit models) and "
        "[`ml/models/review_sentiment/train.py`](../../../models/review_sentiment/train.py) (reviews).",
        "",
        "## Raw file",
        "",
        f"{n:,} rentals. Fit labels: " + ", ".join(f"{k} {v:,}" for k, v in labels.most_common()) + ".",
        f"Exact duplicate rows (identical in every field): {exact_dup:,}.",
        "",
        "| Field | Missing in raw | How it is handled |",
        "|---|---|---|",
    ]
    how = {
        "weight": "parsed from text like `137lbs`; blank stays blank, then the training-set median is used",
        "bust size": "split into band (34) and cup (d); blank stays blank, band and cup number get the training-set median; the cup label goes to the `other / missing` bucket",
        "body type": "one-hot encoded; blank goes to the `other / missing` bucket (shared with rare values)",
        "age": "blank stays blank, then the training-set median",
        "height": "parsed from text like `5' 8\"`; blank stays blank, then the training-set median",
        "rented for": "blank goes to the `other / missing` bucket",
        "rating": "not a fit-model input (only known after the rental); sentiment drops these reviews",
        "review_text": "not a fit-model input; sentiment drops these reviews",
        "review_summary": "not used",
    }
    for f in RAW_FIELDS:
        if missing[f]:
            L.append(f"| {f} | {pct(missing[f])} | {how.get(f, '')} |")
    L += ["", "Values present but unusable are cleared to blank (then imputed like a missing value) instead of "
          "deleting the whole row:", "", "| Field | Plausible range | Unparseable | Out of range | Examples |",
          "|---|---|---|---|---|"]
    for f, u in unusable.items():
        L.append(f"| {f} | {u['range'][0]} to {u['range'][1]} | {u['unparseable']:,} | {u['out_of_range']:,} | "
                 + ", ".join(f"`{e}`" for e in u["examples"]) + " |")
    L += [f"| bust size | band 26 to 50 | {bust_bad:,} | | |", ""]
    L += [
        "## After cleaning (fit models)",
        "",
        "| Step | Rows |",
        "|---|---|",
        f"| Raw | {n:,} |",
        f"| Drop rows without a fit label | {len(labelled):,} (removed {n - len(labelled):,}) |",
        f"| Drop rows identical to another row on every model input and the label | {len(clean):,} (removed {feature_dups:,}) |",
        "",
        f"Only {exact_dup:,} of the {feature_dups:,} removed rows are exact duplicates. The rest are different "
        "rentals (different user, item or date) that look the same to the model: same body measurements, size, "
        "category and outcome. Keeping them would let the same example sit in both the training and the test split, "
        "which makes test scores look better than they are, so one copy is kept.",
        "",
        "Fit labels after cleaning: " + ", ".join(f"{k} {v:,}" for k, v in after_labels.most_common()) + ".",
        "",
        "Still blank after cleaning (filled at training time with the **training split's** median, so no "
        "test information leaks in; blank categories go to an `other / missing` bucket):",
        "",
        "| Feature | Blank rows | Share |",
        "|---|---|---|",
    ]
    for k, v in after_missing.items():
        L.append(f"| {k} | {v:,} | {100 * v / len(clean):.1f}% |")
    L += [
        "",
        "## Reviews (sentiment model)",
        "",
        f"- No rating: {no_rating:,} reviews, dropped (no label).",
        f"- Empty review text: {no_text:,}, dropped (nothing to learn from).",
        f"- Used: {usable_reviews:,} reviews.",
        "",
    ]
    (REPORTS / "RTR_BEFORE_AFTER.md").write_text("\n".join(L), encoding="utf-8")
    print("Wrote reports/RTR_BEFORE_AFTER.md")
    print(json.dumps(prof["fit_models"], indent=1))


if __name__ == "__main__":
    main()
