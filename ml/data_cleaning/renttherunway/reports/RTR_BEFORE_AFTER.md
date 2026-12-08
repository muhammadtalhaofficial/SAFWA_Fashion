# RentTheRunway clothing-fit data: before and after cleaning

Generated 2026-12-07T15:02:46Z by [`before_after_report.py`](../before_after_report.py).
Cleaning code: [`ml/common/fit_data.py`](../../../common/fit_data.py) (fit models) and [`ml/models/review_sentiment/train.py`](../../../models/review_sentiment/train.py) (reviews).

## Raw file

192,544 rentals. Fit labels: fit 142,058, small 25,779, large 24,707.
Exact duplicate rows (identical in every field): 189.

| Field | Missing in raw | How it is handled |
|---|---|---|
| bust size | 18,411 (9.6%) | split into band (34) and cup (d); blank stays blank, band and cup number get the training-set median; the cup label goes to the `other / missing` bucket |
| weight | 29,982 (15.6%) | parsed from text like `137lbs`; blank stays blank, then the training-set median is used |
| rating | 82 (0.0%) | not a fit-model input (only known after the rental); sentiment drops these reviews |
| rented for | 10 (0.0%) | blank goes to the `other / missing` bucket |
| review_text | 2 (0.0%) | not a fit-model input; sentiment drops these reviews |
| body type | 14,637 (7.6%) | one-hot encoded; blank goes to the `other / missing` bucket (shared with rare values) |
| review_summary | 16 (0.0%) | not used |
| height | 677 (0.4%) | parsed from text like `5' 8"`; blank stays blank, then the training-set median |
| age | 960 (0.5%) | blank stays blank, then the training-set median |

Values present but unusable are cleared to blank (then imputed like a missing value) instead of deleting the whole row:

| Field | Plausible range | Unparseable | Out of range | Examples |
|---|---|---|---|---|
| weight | 70 to 400 | 0 | 6 | `50lbs`, `58lbs` |
| height | 48 to 84 | 0 | 0 |  |
| age | 12 to 99 | 0 | 131 | `117`, `0`, `116`, `3`, `2` |
| size | 0 to 58 | 0 | 0 |  |
| bust size | band 26 to 50 | 0 | | |

## After cleaning (fit models)

| Step | Rows |
|---|---|
| Raw | 192,544 |
| Drop rows without a fit label | 192,544 (removed 0) |
| Drop rows identical to another row on every model input and the label | 179,247 (removed 13,297) |

Only 189 of the 13,297 removed rows are exact duplicates. The rest are different rentals (different user, item or date) that look the same to the model: same body measurements, size, category and outcome. Keeping them would let the same example sit in both the training and the test split, which makes test scores look better than they are, so one copy is kept.

Fit labels after cleaning: fit 130,238, small 25,101, large 23,908.

Still blank after cleaning (filled at training time with the **training split's** median, so no test information leaks in; blank categories go to an `other / missing` bucket):

| Feature | Blank rows | Share |
|---|---|---|
| weight_lbs | 28,085 | 15.7% |
| height_in | 662 | 0.4% |
| bmi | 28,521 | 15.9% |
| age | 1,048 | 0.6% |
| size | 0 | 0.0% |
| bust_band | 17,360 | 9.7% |
| cup_num | 23,559 | 13.1% |
| body_type | 13,903 | 7.8% |
| category | 0 | 0.0% |
| rented_for | 9 | 0.0% |
| bust_cup | 17,360 | 9.7% |

## Reviews (sentiment model)

- No rating: 82 reviews, dropped (no label).
- Empty review text: 2, dropped (nothing to learn from).
- Used: 192,460 reviews.
