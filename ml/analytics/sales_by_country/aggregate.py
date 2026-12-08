"""Customer geography from the cleaned UCI Online Retail II data.

Reads the clean file written by ml/data_cleaning/online_retail/profile_and_clean.py
(duplicates, postage/fees/adjustments, zero-price lines and write-offs removed;
returns kept as negative lines) and aggregates per country:

  revenue    net of returns, guests included          (GBP)
  customers  distinct identified customers            (guests have no id)
  invoices   distinct sales invoices (not returns)
  units      units sold minus units returned

'Unknown' (the raw 'Unspecified') counts in the totals but is not ranked.

Run:
    backend/.venv/Scripts/python.exe -I ml/data_cleaning/online_retail/profile_and_clean.py
    backend/.venv/Scripts/python.exe -I ml/analytics/sales_by_country/aggregate.py

Output: ml/analytics/sales_by_country/artifacts/geography.json
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ML = HERE.parents[1]
ART = HERE / "artifacts"
CLEAN = ML / "datasets" / "cleaned" / "retail" / "online_retail_clean.csv"
CLEAN_PROFILE = ML / "data_cleaning" / "online_retail" / "reports" / "retail_02_clean_profile.json"


def aggregate(path: Path) -> dict:
    per: dict[str, dict] = {}
    all_customers: set[str] = set()
    lines = 0
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            lines += 1
            c = per.setdefault(r["country"], {"revenue": 0.0, "returns": 0.0, "units": 0, "customers": set(), "invoices": set()})
            value, qty = float(r["line_value"]), int(r["quantity"])
            c["revenue"] += value
            c["units"] += qty
            if r["is_return"] == "1":
                c["returns"] += -value
            else:
                c["invoices"].add(r["invoice"])
            if r["customer_id"]:
                c["customers"].add(r["customer_id"])
                all_customers.add(r["customer_id"])

    total_rev = sum(c["revenue"] for c in per.values()) or 1.0
    total_cust = len(all_customers) or 1
    rows = [
        {
            "country": k,
            "customers": len(c["customers"]),
            "invoices": len(c["invoices"]),
            "units": c["units"],
            "revenue": round(c["revenue"]),
            "returns": round(c["returns"]),
            "revenue_pct": round(100 * c["revenue"] / total_rev, 2),
            "customer_pct": round(100 * len(c["customers"]) / total_cust, 2),
        }
        for k, c in per.items()
    ]
    ranked = [r for r in rows if r["country"] != "Unknown"]
    profile = json.loads(CLEAN_PROFILE.read_text(encoding="utf-8")) if CLEAN_PROFILE.exists() else {}
    return {
        "task": "customer geography (customers / orders / revenue by country)",
        "dataset": "UCI Online Retail II (2009-2011, UK online retailer), cleaned",
        "method": "Cleaned data (ml/data_cleaning/online_retail/reports/RETAIL_BEFORE_AFTER.md): duplicates, postage, fees, "
                  "adjustments and zero-price lines removed; revenue is net of returns and includes guest purchases.",
        "cleaned": True,
        "total_rows": lines,
        "total_customers": len(all_customers),
        "total_revenue": round(sum(c["revenue"] for c in per.values())),
        "total_returns": round(sum(c["returns"] for c in per.values())),
        "guest_revenue": round(profile.get("guest_value_gbp", 0)),
        "countries": len(ranked),
        "date_range": profile.get("date_range"),
        "top_by_customers": sorted(ranked, key=lambda r: r["customers"], reverse=True)[:12],
        "top_by_revenue": sorted(ranked, key=lambda r: r["revenue"], reverse=True)[:12],
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def main() -> None:
    if not CLEAN.exists():
        raise SystemExit(f"{CLEAN} not found. Run ml/data_cleaning/online_retail/profile_and_clean.py first.")
    result = aggregate(CLEAN)
    ART.mkdir(parents=True, exist_ok=True)
    out = ART / "geography.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Countries: {result['countries']}   Customers: {result['total_customers']:,}")
    print(f"Revenue (net of returns): £{result['total_revenue']:,}   Returns: £{result['total_returns']:,}")
    for r in result["top_by_revenue"][:8]:
        print(f"  {r['country']:<18} {r['customers']:>6,} customers  £{r['revenue']:>12,}")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
