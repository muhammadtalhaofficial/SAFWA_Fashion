# 16 · Customer segments: RFM K-Means (H&M)

Groups the 1.34 million H&M customers who bought before 2020-08-24 by how recently, how
often and how much they bought, then checks the groups on the 4 weeks after that date,
which were never used. Served to the admin console (ML Analytics, "Customer segments")
through `GET /api/ai/customer-segments`.

```bash
backend/.venv/Scripts/python.exe ml/data_cleaning/hm/step4_customer_features.py   # about 2 minutes
backend/.venv/Scripts/python.exe ml/models/customer_rfm_segments/train.py              # about 4 minutes
```

| File | What it is |
|---|---|
| [`../../data_cleaning/hm/step4_customer_features.py`](../../data_cleaning/hm/step4_customer_features.py) | one row per customer: features before the cutoff, outcome after it |
| [`train.py`](train.py) | K-Means (k-means++ seeding), silhouette, Davies-Bouldin, stability, RFM-score baseline, charts |
| [`reports/CUSTOMER_SEGMENTS.md`](reports/CUSTOMER_SEGMENTS.md) | results: choosing k, the segments, held-out check, feature sets tried |
| [`charts/`](charts/) | choosing k, segments on two principal components, held-out buy rate per segment |
| [`artifacts/customer_segments.json`](artifacts/customer_segments.json) | what the backend serves (scaler and centroids included, so new customers can be assigned) |

## Method in short

- **Features:** recency, frequency (shopping days) and monetary (spend), each log(1 + x)
  then standardised. Age and online share describe the segments but do not form them.
- **k:** tried 2 to 8, three random seeds each. Rule: highest silhouette among k = 3..8 whose
  stability (adjusted Rand index between seeds) is at least 0.9. Result: **k = 4**
  (silhouette 0.385, stability 0.992).
- **Check:** share of the variance in "bought again in the held-out 4 weeks" explained by the
  segments: **0.174 for K-Means vs 0.160 for classic rule-based RFM scores** (quintiles R+F+M).

## Segments

| # | Segment | Customers | Revenue | Bought again in held-out weeks |
|---|---|---|---|---|
| 1 | Active frequent high spenders | 20.6% | 64.6% | 45.1% |
| 2 | Lapsed regular buyers | 24.3% | 24.2% | 15.3% |
| 3 | Lapsed occasional buyers | 40.0% | 6.6% | 3.2% |
| 4 | Cooling occasional buyers, under 30 | 15.1% | 4.6% | 15.0% |

Each segment has a suggested action (protect, win back, nudge, light reminders) generated
from its medians by fixed rules, listed in the report.

An earlier model grouped customers by profile flags only (age, newsletter, club status) with
no purchase data; it was removed because this one replaced it.
