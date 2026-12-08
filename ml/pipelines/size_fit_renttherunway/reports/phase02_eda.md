# RentTheRunway clothing fit · Phase 2: Exploratory Data Analysis (EDA)

Script: [`phase02_eda.py`](../phase02_eda.py). Generated 2026-12-07 15:31 UTC.


## Step 6 · Data Overview

192,544 rentals × 15 columns: 9 candidate inputs, 1 target (`fit`), 5 post-rental or id columns. Below, the first five rentals with measurements parsed from text.

| weight (lb) | height (in) | bust | age | size | body type | category | rented for | fit |
|---|---|---|---|---|---|---|---|---|
| 137 | 68 | 34.0d | 28 | 14 | hourglass | romper | vacation | fit |
| 132 | 66 | 34.0b | 36 | 12 | straight & narrow | gown | other | fit |
| — | 64 | None | 116 | 4 | — | sheath | party | fit |
| 135 | 65 | 34.0c | 34 | 8 | pear | dress | formal affair | fit |
| 145 | 69 | 34.0b | 27 | 12 | athletic | gown | wedding | fit |


## Step 7 · Statistical Analysis

| Feature | Count | Mean | Median | Mode | Std | Min | Q1 | Q3 | Max | Skew |
|---|---|---|---|---|---|---|---|---|---|---|
| weight_lbs | 162,562 | 137.392 | 135 | 130 | 21.9 | 50 | 123 | 148 | 300 | 1.396 |
| height_in | 191,867 | 65.311 | 65 | 64 | 2.663 | 54 | 63 | 67 | 78 | 0.1383 |
| bust_band | 174,133 | 34.201 | 34 | 34 | 1.745 | 28 | 34 | 36 | 48 | 0.4991 |
| age | 191,584 | 33.871 | 32 | 31 | 8.058 | 0 | 29 | 37 | 117 | 1.502 |
| size | 192,544 | 12.245 | 12 | 8 | 8.495 | 0 | 8 | 16 | 58 | 1.324 |
| rating | 192,462 | 9.092 | 10 | 10 | 1.43 | 2 | 8 | 10 | 10 | -1.838 |

| Feature | Count | Distinct | Mode | Mode share | Top values |
|---|---|---|---|---|---|
| body_type | 177,907 | 7 | hourglass | 31.1% | hourglass (55,349), athletic (43,667), pear (22,135), petite (22,131) |
| category | 192,544 | 68 | dress | 48.2% | dress (92,884), gown (44,381), sheath (19,316), shift (5,365) |
| rented_for | 192,534 | 9 | wedding | 30.0% | wedding (57,784), formal affair (40,408), party (35,626), everyday (16,822) |
| cup | 174,133 | 13 | c | 28.5% | c (49,634), b (49,110), d (45,008), a (15,286) |

Median renter: 135 lb, 65 in, age 32, size 12. Ratings are heavily skewed to the top (median 10 of 10).


## Step 8 · Missing Values Analysis

| Feature | Missing | Share |
|---|---|---|
| weight_lbs | 29,982 | 15.6% |
| bust_band | 18,411 | 9.6% |
| cup | 18,411 | 9.6% |
| body_type | 14,637 | 7.6% |
| age | 960 | 0.5% |
| height_in | 677 | 0.4% |
| rented_for | 10 | 0.0% |
| size | 0 | 0.0% |
| category | 0 | 0.0% |

![missing values](../charts/phase02_missing.svg)

| Rows missing | Rows | Share 'small' | Share 'large' |
|---|---|---|---|
| weight_lbs | 29,982 | 13.0% | 12.5% |
| bust_band | 18,411 | 13.4% | 12.3% |
| body_type | 14,637 | 14.3% | 11.2% |
| (all rentals) | 192,544 | 13.4% | 12.8% |

Missing rows have about the same outcome mix as all rentals, so blanks look random rather than tied to fit. That supports filling them (Phase 3 and 4) instead of dropping 16% of the data.


## Step 9 · Duplicate Detection

| Check | Rows | Meaning |
|---|---|---|
| Exact duplicates (every column equal) | 189 | the same record stored twice |
| Same user, item and review date | 193 | likely the same rental entered twice |
| Same model inputs and target | 13,297 | different rentals the model cannot tell apart |
| Customers with more than one rental | 33,747 | normal: repeat customers |

Phase 3 removes the exact copies and the rows identical on every model input and target, so the same example cannot sit in both the training and the test split.


## Step 10 · Outlier Detection

| Feature | IQR fence (1.5×) | Outside IQR | Plausible range | Implausible | Implausible examples |
|---|---|---|---|---|---|
| weight_lbs | 85.5 to 185.5 | 4,952 | 70 to 400 | 6 | 50, 58 |
| height_in | 57.0 to 73.0 | 228 | 48 to 84 | 0 |  |
| bust_band | 31.0 to 39.0 | 1,850 | 26 to 50 | 0 |  |
| age | 17.0 to 49.0 | 10,254 | 12 to 99 | 131 | 0, 1, 2, 3, 4, 5 |
| size | -4.0 to 28.0 | 6,337 | 0 to 58 | 0 |  |

Values outside the IQR fence are mostly real people (tall, heavy, petite) and stay. Only values that cannot be right (age 0 or 117, 50 lb adults) are treated as errors in Phase 3.


## Step 11 · Data Visualization

![target distribution](../charts/phase02_target.svg)

![weight (lb)](../charts/phase02_hist_weight_lbs.svg)

![height (in)](../charts/phase02_hist_height_in.svg)

![age](../charts/phase02_hist_age.svg)

![size rented](../charts/phase02_hist_size.svg)

![fit by size](../charts/phase02_fit_by_size.svg)

![categories](../charts/phase02_categories.svg)

![misfit by body type](../charts/phase02_misfit_by_body.svg)


## Step 12 · Correlation Analysis

![correlation heatmap](../charts/phase02_correlation.svg)

| Feature A | Feature B | Pearson r |
|---|---|---|
| weight_lbs | size | 0.851 |
| bust_band | size | 0.66 |
| weight_lbs | bust_band | 0.642 |
| weight_lbs | height_in | 0.384 |
| height_in | size | 0.229 |
| bust_band | age | 0.171 |

| Feature | r with fit direction | r with did-not-fit |
|---|---|---|
| weight_lbs | -0.019 | 0.008 |
| height_in | -0.015 | -0.006 |
| bust_band | -0.015 | 0.002 |
| age | -0.015 | -0.004 |
| size | -0.107 | 0.029 |

| Categorical feature | Cramér's V with fit |
|---|---|
| body_type | 0.02 |
| category | 0.097 |
| rented_for | 0.069 |
| cup | 0.015 |

Body measurements are strongly related to each other (weight, bust and size move together) but each is only weakly related to fit on its own. Fit depends on the **mismatch** between a body and the size chosen, which is why Phase 4 engineers interaction and deviation features rather than relying on raw measurements.
