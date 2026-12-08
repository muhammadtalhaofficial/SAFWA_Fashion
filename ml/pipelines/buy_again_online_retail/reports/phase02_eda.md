# Online Retail II customer repeat purchase · Phase 2: Exploratory Data Analysis (EDA)

Script: [`phase02_eda.py`](../phase02_eda.py). Generated 2026-12-07 17:05 UTC.


## Step 6 · Data Overview

1,067,371 rows; **one row is one product line on one invoice**. A customer's purchase (basket) is all lines sharing an invoice number.

| Invoice | StockCode | Description | Quantity | Date | Price | Customer ID | Country |
|---|---|---|---|---|---|---|---|
| 489434 | 85048 | 15CM CHRISTMAS GLASS BALL 20 L | 12 | 2009-12-01 07:45 | 6.95 | 13085 | United Kingdom |
| 489434 | 79323P | PINK CHERRY LIGHTS | 12 | 2009-12-01 07:45 | 6.75 | 13085 | United Kingdom |
| 489434 | 79323W |  WHITE CHERRY LIGHTS | 12 | 2009-12-01 07:45 | 6.75 | 13085 | United Kingdom |
| 489434 | 22041 | RECORD FRAME 7" SINGLE SIZE  | 48 | 2009-12-01 07:45 | 2.1 | 13085 | United Kingdom |
| 489434 | 21232 | STRAWBERRY CERAMIC TRINKET BOX | 24 | 2009-12-01 07:45 | 1.25 | 13085 | United Kingdom |

| Item | Value |
|---|---|
| Invoices | 53,628 |
| Products (stock codes) | 5,305 |
| Customers | 5,942 |
| Countries | 43 |
| Date range | 2009-12-01 to 2011-12-09 |


## Step 7 · Statistical Analysis

| Feature | Count | Mean | Median | Mode | Std | Min | Q1 | Q3 | Max | Skew |
|---|---|---|---|---|---|---|---|---|---|---|
| Quantity | 1,067,371 | 9.939 | 3 | 1 | 172.706 | -80,995 | 1 | 10 | 80,995 | 3.996 |
| Price (£) | 1,067,371 | 4.649 | 2.1 | 1.25 | 123.553 | -53,594 | 1.25 | 4.15 | 38,970 | -69.165 |
| Line value (£) | 1,067,371 | 18.07 | 9.9 | 15 | 292.42 | -168,470 | 3.75 | 17.7 | 168,470 | -12.442 |

| Feature | Count | Distinct | Mode | Mode share | Top values |
|---|---|---|---|---|---|
| Country | 1,067,371 | 43 | United Kingdom | 91.9% | United Kingdom (981,330), EIRE (17,866), Germany (17,624) |
| StockCode | 1,067,371 | 5,304 | 85123A | 0.5% | 85123A (5,829), 22423 (4,424), 85099B (4,216) |
| Description | 1,062,989 | 5,655 | WHITE HANGING HEART T-LIGHT HOLDER | 0.6% | WHITE HANGING HEART T-LIGHT HOLDER (5,918), REGENCY CAKESTAND 3 TIER (4,412), JUMBO BAG RED RETROSPOT (3,469) |

The typical line is small (median 3 units at £2.10), but the extremes are huge in both directions (skew 4): bulk orders, cancellations with negative quantities and accounting adjustments. The UK dominates the country column.


## Step 8 · Missing Values Analysis

| Column | Missing | Share |
|---|---|---|
| Customer ID | 243,007 | 22.77% |
| Description | 4,382 | 0.41% |
| Invoice | 0 | 0.00% |
| StockCode | 0 | 0.00% |
| Quantity | 0 | 0.00% |
| InvoiceDate | 0 | 0.00% |
| Price | 0 | 0.00% |
| Country | 0 | 0.00% |

![missing values](../charts/phase02_missing.svg)

**Customer ID** is blank on 22.8% of lines (13.7% of the money). These are guest checkouts: they are real sales, but they cannot be linked to a person, so they cannot be used to learn *customer* behaviour. **Description** is blank on a few thousand lines, almost all of them zero-price adjustments.


## Step 9 · Duplicate Detection

| Check | Rows | Meaning |
|---|---|---|
| Exact duplicate lines (all 8 columns equal) | 34,335 | the same line stored twice |
| Invoices with more than one line | 40,334 | normal: a basket has many products |

34,335 lines (3.2%) are exact copies (same invoice, product, quantity, time, price and customer). They would double-count sales and are removed in Phase 3.


## Step 10 · Outlier Detection

| Feature | IQR fence (1.5×) | Outside fence | Share |
|---|---|---|---|
| Quantity | -12.50 to 23.50 | 116,489 | 10.9% |
| Price | -3.10 to 8.50 | 68,105 | 6.4% |
| Line value | -17.18 to 38.63 | 90,922 | 8.5% |

| Unusual values | Lines | What they are |
|---|---|---|
| Quantity ≤ 0 | 22,950 | cancellations (invoice 'C…') and stock write-offs |
| of which on non-cancelled invoices | 3,457 | write-offs: not sales |
| Price ≤ 0 | 6,207 | free samples, write-offs, bad-debt adjustments |
| Non-product stock codes | 5,913 | POST 2,122, DOT 1,446, M 1,421, C2 282, D 177, S 104 |
| Cancellation lines | 19,494 | returns: real, kept as negative quantities |

| Largest |quantity| | Invoice | Product | Price |
|---|---|---|---|
| -80,995 | C581484 | PAPER CRAFT , LITTLE BIRDIE | 2.08 |
| 80,995 | 581483 | PAPER CRAFT , LITTLE BIRDIE | 2.08 |
| -74,215 | C541433 | MEDIUM CERAMIC TOP STORAGE JAR | 1.04 |
| 74,215 | 541431 | MEDIUM CERAMIC TOP STORAGE JAR | 1.04 |
| 19,152 | 497946 | BLACK AND WHITE PAISLEY FLOWER MUG | 0.1 |

The fences flag 10.9% of quantities and 6.4% of prices because the distributions are so skewed; most of those are genuine wholesale orders and stay. Lines that are **not sales** (postage, fees, write-offs, price ≤ 0) are removed in Phase 3. The giant orders (80,995 units) were cancelled the same day, so they cancel out once returns are netted per customer.


## Step 11 · Data Visualization

![monthly revenue](../charts/phase02_monthly_revenue.svg)

Strong seasonality: revenue climbs every autumn to a November peak (Christmas gift buying) and falls in December–January. A model of 'will this customer come back in the next 90 days' must therefore use the **same calendar window** for every customer, which the single cutoff date of Phase 4 does.

![countries](../charts/phase02_countries.svg)

![line values](../charts/phase02_line_value_log.svg)

![hours](../charts/phase02_hours.svg)

| Weekday | Mon | Tue | Wed | Thu | Fri | Sat | Sun |
|---|---|---|---|---|---|---|---|
| Lines | 185,982 | 192,425 | 181,644 | 198,438 | 150,834 | 402 | 138,152 |

Trading happens in office hours and almost never on Saturdays: many customers are small businesses (gift shops) buying wholesale, which is why frequency and basket size vary so much between customers.


## Step 12 · Correlation Analysis

![correlation](../charts/phase02_correlation.svg)

| Column A | Column B | Pearson r |
|---|---|---|
| quantity | line_value | 0.763 |
| hour | is_guest | 0.169 |
| is_cancellation | is_guest | -0.062 |
| price | line_value | 0.061 |
| line_value | is_cancellation | -0.045 |
| price | is_cancellation | 0.044 |

Apart from line value (which is quantity × price), line-level columns are only weakly related; quantity and price have r = -0.001, because a few extreme lines dominate Pearson's r on raw values. Correlation that matters for the task is between **customer-level** features (how often, how recently, how much), which only exist after aggregation; Phase 4 builds them and checks their correlation again before choosing features.
