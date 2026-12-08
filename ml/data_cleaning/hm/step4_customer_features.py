"""STEP 4 · Per-customer features at a cutoff date, plus what happened next.

Builds one row per customer who bought before the cutoff, from the CLEAN transactions
(step 2). Everything in the feature columns uses only purchases BEFORE the cutoff; the
outcome columns use only the weeks AFTER it. This is the time split used by:
  - ml/models/customer_rfm_segments   (RFM K-Means; outcome used to check segments are useful)
  - churn prediction (next step of the plan; outcome is the label)

Default cutoff 2020-08-24 (a Monday): the last 30 days of data (2020-08-24 to 2020-09-22)
are held back as "the future". Other cutoffs can be passed on the command line; the churn
model uses an earlier one to train (2020-07-25, outcome 2020-07-25 to 2020-08-23) and the
end of the data (2020-09-23, no outcome) to score customers today:
  backend/.venv/Scripts/python.exe ml/data_cleaning/hm/step4_customer_features.py 2020-07-25

Input : ml/datasets/cleaned/hm/hm_transactions_clean.csv, hm_customers_clean.csv
Output: ml/datasets/cleaned/hm/hm_customer_features.csv   (+ 200-row sample in processed/hm_samples)
        ml/data_cleaning/hm/reports/hm_04_customer_features.json   (summary)

Run (after step 2):
  backend/.venv/Scripts/python.exe ml/data_cleaning/hm/step4_customer_features.py
"""

from __future__ import annotations

import csv
import json
import sys
import time
from datetime import date

import numpy as np

from hm_common import CLEAN_DIR, REPORT_DIR, SAMPLE_DIR, Progress, describe

DEFAULT_CUTOFF = date(2020, 8, 24)
CUTOFF = date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CUTOFF
OUTCOME_DAYS = 30                # the "next 4 weeks" window after the cutoff
END = date(2020, 9, 22)          # last day in the data
RECENT_WEEKS = 8                 # "recent activity" window before the cutoff
_SUFFIX = "" if CUTOFF == DEFAULT_CUTOFF else f"_{CUTOFF.isoformat()}"
OUT = CLEAN_DIR / f"hm_customer_features{_SUFFIX}.csv"
SUMMARY = REPORT_DIR / f"hm_04_customer_features{_SUFFIX}.json"

COLUMNS = [
    "customer_idx", "age", "age_missing", "club_active", "fashion_news", "active_flag",
    # behaviour before the cutoff
    "recency_days", "tenure_days", "visits", "units", "spend", "avg_units_per_visit",
    "avg_price", "online_share", "visits_last_8w", "spend_last_8w",
    # what happened after the cutoff (outcome, never a feature)
    "bought_next_4w", "visits_next_4w", "spend_next_4w",
]


def main() -> None:
    t0 = time.time()
    # customer profile columns
    prof = {}
    with open(CLEAN_DIR / "hm_customers_clean.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            prof[int(r["customer_idx"])] = r
    n = max(prof) + 1

    first = np.full(n, -1, np.int32)      # day numbers relative to CUTOFF (negative = before)
    last = np.full(n, -10**6, np.int32)
    visits = np.zeros(n, np.int32)
    units = np.zeros(n, np.int64)
    spend = np.zeros(n)
    online = np.zeros(n, np.int64)
    v8 = np.zeros(n, np.int32)
    s8 = np.zeros(n)
    nv = np.zeros(n, np.int32)
    ns = np.zeros(n)
    last_day_seen = np.full(n, -10**6, np.int32)
    seen_before = np.zeros(n, bool)

    prog = Progress("transactions")
    day_cache: dict[str, int] = {}
    with open(CLEAN_DIR / "hm_transactions_clean.csv", encoding="utf-8", newline="") as f:
        rd = csv.reader(f)
        h = next(rd)
        i_d, i_c, i_p, i_ch, i_q = (h.index(k) for k in ("t_dat", "customer_idx", "price", "sales_channel_id", "quantity"))
        for r in rd:
            prog.tick()
            ds = r[i_d]
            d = day_cache.get(ds)
            if d is None:
                d = day_cache[ds] = (date.fromisoformat(ds) - CUTOFF).days
            c = int(r[i_c])
            q = int(r[i_q])
            amount = float(r[i_p]) * q
            new_visit = last_day_seen[c] != d
            last_day_seen[c] = d
            if d < 0:  # before the cutoff -> features
                if not seen_before[c]:
                    seen_before[c] = True
                    first[c] = d
                last[c] = d
                visits[c] += new_visit
                units[c] += q
                spend[c] += amount
                if r[i_ch] == "2":
                    online[c] += q
                if d >= -7 * RECENT_WEEKS:
                    v8[c] += new_visit
                    s8[c] += amount
            elif d < OUTCOME_DAYS:  # inside the outcome window -> outcome
                nv[c] += new_visit
                ns[c] += amount

    keep = np.flatnonzero(seen_before)
    print(f"{len(keep):,} customers bought before {CUTOFF}; writing features …")
    sample = []
    with open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for c in keep:
            p = prof[int(c)]
            row = [
                int(c), p["age"], p["age_missing"], int(p["club_member_status"] == "ACTIVE"),
                int(p["fashion_news_frequency"] != "NONE"), p["active"],
                int(-last[c]), int(-first[c]), int(visits[c]), int(units[c]), round(float(spend[c]), 5),
                round(units[c] / visits[c], 3), round(float(spend[c]) / units[c], 6), round(online[c] / units[c], 4),
                int(v8[c]), round(float(s8[c]), 5),
                int(nv[c] > 0), int(nv[c]), round(float(ns[c]), 5),
            ]
            w.writerow(row)
            if len(sample) < 200:
                sample.append(row)
    if not _SUFFIX:
        SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
        with open(SAMPLE_DIR / "hm_customer_features_sample.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(COLUMNS)
            w.writerows(sample)

    bought = nv[keep] > 0
    summary = {
        "cutoff": CUTOFF.isoformat(),
        "outcome_window": [CUTOFF.isoformat(), min(END, date.fromordinal(CUTOFF.toordinal() + OUTCOME_DAYS - 1)).isoformat()],
        "customers_with_history": int(len(keep)),
        "customers_new_after_cutoff": int(((nv > 0) & ~seen_before).sum()),
        "bought_next_4w_rate": round(float(bought.mean()), 4),
        "recency_days": describe((-last[keep]).tolist()),
        "visits": describe(visits[keep].tolist()),
        "spend": describe(spend[keep].tolist()),
        "columns": COLUMNS,
        "note": "Feature columns use purchases before the cutoff only; *_next_4w columns are the outcome.",
        "runtime_seconds": round(time.time() - t0, 1),
    }
    SUMMARY.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"Bought again in the next 4 weeks: {summary['bought_next_4w_rate']:.1%}. "
          f"Saved {OUT} in {summary['runtime_seconds']}s")


if __name__ == "__main__":
    main()
