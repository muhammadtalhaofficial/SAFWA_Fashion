"""STEP 3 · Write the BEFORE vs AFTER cleaning report.

Reads the outputs of step 1 (raw profile) and step 2 (cleaning log + clean
profile) and writes one human-readable report:
  ml/data_cleaning/hm/reports/HM_BEFORE_AFTER.md

Run (after steps 1 and 2):
  backend/.venv/Scripts/python.exe ml/data_cleaning/hm/step3_before_after_report.py
"""

from __future__ import annotations

import csv
from itertools import islice

from hm_common import (
    BEFORE_AFTER_MD, CLEAN_PROFILE_JSON, CLEANING_LOG_JSON, RAW_PROFILE_JSON, RAW_TRANSACTIONS, ROOT, SAMPLE_DIR,
    load_json, raw_file,
)


def n(v) -> str:
    if isinstance(v, float):
        return f"{v:,.4f}" if abs(v) < 10 else f"{v:,.1f}"
    return f"{v:,}" if isinstance(v, int) else str(v)


def table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(n(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def missing_total(prof: dict) -> int:
    return sum(v["missing"] for v in prof["missing"].values())


def first_rows(path, k: int = 4) -> list[list[str]]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(islice(csv.reader(f), k))


def main() -> None:
    raw = load_json(RAW_PROFILE_JSON)
    clean = load_json(CLEAN_PROFILE_JSON)
    steps = load_json(CLEANING_LOG_JSON)["steps"]
    rc, ra, rt = raw["customers"], raw["articles"], raw["transactions"]
    cc, ca, ct = clean["customers"], clean["articles"], clean["transactions"]

    md = [
        "# H&M data: before and after cleaning",
        "",
        f"Generated {clean['generated']} by `ml/data_cleaning/hm/step3_before_after_report.py` from the outputs of "
        "`step1_profile_raw.py` (raw data, untouched) and `step2_clean.py` (cleaning).",
        "",
        "Dataset: **H&M Personalized Fashion Recommendations** (Kaggle): `transactions_train.csv`, "
        "`articles.csv`, `customers.csv`.",
        "",
        "## 1. Summary",
        "",
        table(["", "Before (raw)", "After (clean)"], [
            ["Transactions", f"{rt['rows']:,} rows (1 row per unit)", f"{ct['line_items']:,} line items "
                                                                       f"({ct['units_sold']:,} units)"],
            ["Customers", f"{rc['rows']:,}", f"{cc['rows']:,}"],
            ["Articles", f"{ra['rows']:,}", f"{ca['rows']:,}"],
            ["Missing values (customers)", missing_total(rc), cc["missing_values"]],
            ["Missing values (articles)", missing_total(ra), ca["missing_values"]],
            ["Missing values (transactions)", missing_total(rt), ct["missing_values"]],
            ["Customer columns", rc["columns"], cc["columns"]],
            ["Article columns", ra["columns"], ca["columns"]],
            ["Date range", " to ".join(rt["date_range"]), " to ".join(ct["date_range"])],
        ]),
        "",
        "## 2. Every cleaning rule, in order",
        "",
        table(["Table", "Rule", "What it does", "Rows before", "Rows after", "Removed", "Values changed"],
              [[s["table"], s["rule"], s["description"], s["rows_before"], s["rows_after"], s["rows_removed"],
                s["values_changed"]] for s in steps]),
        "",
        "## 3. Transactions",
        "",
        "### Before",
        "",
        table(["Check", "Result"], [
            ["Rows", rt["rows"]],
            ["Missing values", missing_total(rt)],
            ["Invalid dates", rt["invalid_dates"]],
            ["Non-numeric prices", rt["non_numeric_prices"]],
            ["Prices <= 0", rt["zero_or_negative_prices"]],
            ["Rows with unknown article", rt["rows_with_unknown_article"]],
            ["Rows with unknown customer", rt["rows_with_unknown_customer"]],
            ["Identical repeated rows", rt["exact_duplicate_rows"]],
            ["Estimated price outliers (3·IQR of log price, per product type)", rt["price_outliers_estimated"]],
            ["Price min / median / max", f"{rt['price_exact']['min']:.5f} / {rt['price_sample']['median']:.5f} / "
                                         f"{rt['price_exact']['max']:.5f}"],
            ["Unique customers / articles", f"{rt['unique_customers']:,} / {rt['unique_articles']:,}"],
            ["Sales channels (1 store, 2 online)", ", ".join(f"{k}: {v:,}" for k, v in rt["sales_channel"].items())],
        ]),
        "",
        f"> {rt['duplicate_note']}",
        "",
        f"> {rt['price_note']}",
        "",
        "### After",
        "",
        table(["Check", "Result"], [
            ["Line items", ct["line_items"]],
            ["Units sold (sum of quantity)", ct["units_sold"]],
            ["Missing values", ct["missing_values"]],
            ["Price min / median / max", f"{ct['price_sample']['min']:.5f} / {ct['price_sample']['median']:.5f} / "
                                         f"{ct['price_sample']['max']:.5f}"],
            ["Unique customers / articles", f"{ct['unique_customers']:,} / {ct['unique_articles']:,}"],
            ["Weeks (Monday start)", f"{ct['weeks']} (first and last are partial: {', '.join(ct['partial_weeks'])})"],
            ["Customers who bought on only one day", ct["customers_who_bought_once"]],
            ["Quantity per line", ", ".join(f"{k}: {v:,}" for k, v in ct["quantity_per_line"].items())],
        ]),
        "",
        "## 4. Customers",
        "",
        table(["Column", "Missing before", "Missing after", "Fix"], [
            ["FN", rc["missing"]["FN"]["missing"], 0, "missing = not subscribed, set to 0"],
            ["Active", rc["missing"]["Active"]["missing"], 0, "missing = not active, set to 0"],
            ["club_member_status", rc["missing"]["club_member_status"]["missing"], 0, "UNKNOWN"],
            ["fashion_news_frequency", rc["missing"]["fashion_news_frequency"]["missing"], 0,
             "'None', 'NONE' and missing merged into NONE"],
            ["age", rc["missing"]["age"]["missing"], 0,
             f"{rc['age_outside_16_99']:,} out-of-range ages also cleared; filled with the median, "
             f"age_missing flag kept"],
            ["postal_code", rc["missing"]["postal_code"]["missing"], "dropped", "hashed id, no signal"],
        ]),
        "",
        "Before: fashion_news_frequency values " +
        ", ".join(f"`{k}` {v:,}" for k, v in rc["value_counts"]["fashion_news_frequency"].items()) + ".",
        "",
        "After: " + ", ".join(f"`{k}` {v:,}" for k, v in cc["fashion_news_frequency"].items()) + ".",
        "",
        f"Age before: mean {rc['age']['mean']:.1f}, median {rc['age']['median']:.0f}, range "
        f"{rc['age']['min']:.0f} to {rc['age']['max']:.0f}. "
        f"Age after: mean {cc['age']['mean']:.1f}, median {cc['age']['median']:.0f}, range "
        f"{cc['age']['min']:.0f} to {cc['age']['max']:.0f} ({cc['age_imputed']:,} imputed).",
        "",
        "## 5. Articles",
        "",
        table(["Check", "Before", "After"], [
            ["Columns", ra["columns"], ca["columns"]],
            ["Articles without description", ra["missing"]["detail_desc"]["missing"], ca["without_description"]],
            ["Placeholder labels (Unknown, undefined)", sum(ra["placeholder_labels"].values()), "all set to Unknown"],
            ["Store category", "not present", f"{len(ca['store_category'])} categories"],
            ["Fashion articles (in store categories)", "not present", ca["fashion_articles"]],
        ]),
        "",
        "Columns dropped: " + ", ".join(f"`{c}`" for c in ca["columns_dropped"]) + ".",
        "",
        "Articles per store category: " + ", ".join(f"{k} {v:,}" for k, v in ca["store_category"].items()) + ".",
        "",
        "## 6. What a row looks like",
        "",
        "Raw `transactions_train.csv` (first rows):",
        "",
        "```",
        *[",".join(r) for r in first_rows(raw_file(RAW_TRANSACTIONS))],
        "```",
        "",
        "Clean `hm_transactions_clean.csv` (first rows):",
        "",
        "```",
        *[",".join(r) for r in first_rows(SAMPLE_DIR / "hm_transactions_clean_sample.csv")],
        "```",
        "",
        "## 7. Files produced",
        "",
        table(["File", "Rows", "Used for"], [
            ["hm_transactions_clean.csv", ct["line_items"], "recommendations, churn, anything per purchase"],
            ["hm_weekly_total.csv", ct["aggregate_files"]["hm_weekly_total.csv"], "demand forecasting (store total)"],
            ["hm_weekly_category.csv", ct["aggregate_files"]["hm_weekly_category.csv"],
             "demand forecasting per category"],
            ["hm_customer_activity.csv", ct["aggregate_files"]["hm_customer_activity.csv"],
             "customer segmentation (recency, frequency, spend), churn"],
            ["hm_article_sales.csv", ct["aggregate_files"]["hm_article_sales.csv"], "best sellers, popularity baseline"],
            ["hm_customers_clean.csv", cc["rows"], "customer features"],
            ["hm_articles_clean.csv", ca["rows"], "product features, categories"],
        ]),
        "",
        "Full files are in `ml/datasets/cleaned/hm/` (git-ignored: about 1 GB). The first 200 rows of each are in "
        "`ml/datasets/samples/hm_samples/` so the format can be checked without running the pipeline.",
        "",
    ]
    BEFORE_AFTER_MD.write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote {BEFORE_AFTER_MD}")


if __name__ == "__main__":
    main()
