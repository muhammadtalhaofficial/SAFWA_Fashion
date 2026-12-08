"""Shared paths and helpers for the H&M preprocessing pipeline.

Pipeline (run in order):
  1. step1_profile_raw.py        -> what the RAW data looks like ("BEFORE")
  2. step2_clean.py              -> cleaning, encoding, aggregation ("AFTER")
  3. step3_before_after_report.py -> side-by-side BEFORE vs AFTER report
Then the EDA in ml/exploratory_data_analysis/hm_eda.py reads the cleaned files.

Only the Python standard library + NumPy are used (Windows Application Control
blocks pandas / scikit-learn on this machine), and the 3.5 GB transactions file
is streamed row by row, never loaded into memory.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
os.chdir(ROOT)

# Raw Kaggle files (each csv sits in a folder of the same name after unzipping).
_RAW_CANDIDATES = [
    ROOT / "ml" / "datasets" / "raw" / "H&M Personalized Fashion Recommendations",
    ROOT / "ml" / "datasets" / "raw",
]


def raw_file(name: str) -> Path:
    for base in _RAW_CANDIDATES:
        for p in (base / name / name, base / name):
            if p.is_file():
                return p
    sys.exit(
        f"Raw H&M file '{name}' not found. Download it from\n"
        "https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data\n"
        "and unzip it into ml/datasets/raw/H&M Personalized Fashion Recommendations/."
    )


RAW_TRANSACTIONS = "transactions_train.csv"
RAW_ARTICLES = "articles.csv"
RAW_CUSTOMERS = "customers.csv"

# Outputs
CLEAN_DIR = ROOT / "ml" / "datasets" / "cleaned" / "hm"          # large, git-ignored
SAMPLE_DIR = ROOT / "ml" / "datasets" / "samples" / "hm_samples"  # small, committed
REPORT_DIR = ROOT / "ml" / "data_cleaning" / "hm" / "reports"             # committed

RAW_PROFILE_JSON = REPORT_DIR / "hm_01_raw_profile.json"
CLEANING_LOG_JSON = REPORT_DIR / "hm_02_cleaning_log.json"
CLEAN_PROFILE_JSON = REPORT_DIR / "hm_02_clean_profile.json"
BEFORE_AFTER_MD = REPORT_DIR / "HM_BEFORE_AFTER.md"

# ------------------------------------------------------------------ domain maps

# H&M product_type_name -> the store's category names.
TYPE_TO_CATEGORY = {
    "Sweater": "Sweaters", "Cardigan": "Sweaters",
    "T-shirt": "T-Shirts", "Top": "T-Shirts", "Vest top": "T-Shirts", "Bodysuit": "T-Shirts",
    "Blouse": "Shirts", "Shirt": "Shirts",
    "Polo shirt": "Polos",
    "Hoodie": "Sweatshirts",
    "Jacket": "Outerwear", "Coat": "Outerwear", "Blazer": "Outerwear",
    "Outdoor Waistcoat": "Outerwear", "Tailored Waistcoat": "Outerwear",
    "Trousers": "Trousers", "Outdoor trousers": "Trousers", "Leggings/Tights": "Trousers",
    "Shorts": "Shorts", "Skirt": "Skirts",
    "Dress": "Dresses", "Jumpsuit/Playsuit": "Dresses", "Dungarees": "Dresses",
}
GROUP_TO_CATEGORY = {
    "Shoes": "Footwear", "Accessories": "Accessories", "Bags": "Accessories",
    "Swimwear": "Swimwear",
    "Underwear": "Underwear & Nightwear", "Nightwear": "Underwear & Nightwear",
    "Socks & Tights": "Underwear & Nightwear", "Underwear/nightwear": "Underwear & Nightwear",
}
FASHION_CATEGORIES = {
    "Sweaters", "T-Shirts", "Shirts", "Polos", "Sweatshirts", "Outerwear", "Trousers", "Jeans",
    "Shorts", "Skirts", "Dresses", "Activewear", "Footwear", "Accessories",
}

INDEX_TO_SEGMENT = {
    "Ladieswear": "Women", "Divided": "Women", "Menswear": "Men",
    "Baby/Children": "Kids", "Sport": "Sport",
}


def store_category(product_group: str, product_type: str, garment_group: str, index_group: str) -> str:
    cat = TYPE_TO_CATEGORY.get(product_type)
    if cat == "Trousers" and garment_group == "Trousers Denim":
        cat = "Jeans"
    if cat and index_group == "Sport":
        cat = "Activewear"
    if cat is None:
        cat = GROUP_TO_CATEGORY.get(product_group, "Other")
    return cat


# ------------------------------------------------------------------ helpers


def parse_date(s: str) -> date | None:
    try:
        return date(int(s[0:4]), int(s[5:7]), int(s[8:10])) if len(s) == 10 else None
    except ValueError:
        return None


def read_csv(path: Path):
    with path.open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def load_json(path: Path):
    if not path.exists():
        sys.exit(f"{path.relative_to(ROOT)} is missing: run the previous pipeline step first.")
    return json.loads(path.read_text(encoding="utf-8"))


def describe(values) -> dict:
    """Summary statistics for a numeric sample (NumPy)."""
    import numpy as np

    a = np.asarray(values, dtype=float)
    if a.size == 0:
        return {"count": 0}
    q1, med, q3 = np.percentile(a, [25, 50, 75])
    return {
        "count": int(a.size), "mean": float(a.mean()), "std": float(a.std()),
        "min": float(a.min()), "q1": float(q1), "median": float(med), "q3": float(q3),
        "max": float(a.max()), "p99": float(np.percentile(a, 99)),
    }


class Progress:
    def __init__(self, label: str, every: int = 2_000_000):
        self.label, self.every, self.n = label, every, 0

    def tick(self) -> None:
        self.n += 1
        if self.n % self.every == 0:
            print(f"  {self.label}: {self.n:,} rows", flush=True)
