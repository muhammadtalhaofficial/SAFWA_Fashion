# Online Retail II customer repeat purchase · Phase 3: Data Cleaning

Script: [`phase03_cleaning.py`](../phase03_cleaning.py). Generated 2026-12-07 17:06 UTC.


## Step 13 · Handle Missing Values

| Column | Missing after steps 14-17 | Treatment | Why |
|---|---|---|---|
| Customer ID | 227,089 | kept, flagged is_guest = 1 | real sales (kept for revenue panels) but cannot be linked to a customer, so Phase 4 leaves them out of the customer table |
| Description | 0 | filled from the same stock code | the product is known from its code |
| Others | 0 | - | no blanks left |


## Step 14 · Remove Duplicates

Removed **34,337** duplicate lines: same invoice, product, quantity, time, price and customer. The description is left out of the comparison because it is fixed by the product code (a copy whose description was blank or had extra spaces is still the same line), which is why this is a little more than the exact-copy count of Phase 2. The first copy is kept.


## Step 15 · Handle Outliers

Outliers are handled by **meaning**, not by an IQR cut. Price ≤ 0 and write-offs are not sales and are removed. Cancellations stay as negative lines, so a customer's spend is net of what they sent back. Very large orders are real wholesale purchases and are **kept**; in Phase 4 the customer features are log-transformed, which stops a handful of big buyers from dominating the scale.


## Step 16 · Fix Data Types

| Column | Raw type | Clean type | How |
|---|---|---|---|
| Quantity | text | float | float(); rows that fail are dropped |
| Price | text | float (£) | float() |
| InvoiceDate | text (Excel serial, e.g. 40148.3125) | datetime | 1899-12-30 + serial days |
| Customer ID | text '13085.0' | text '13085' | int(float()) then str |
| Invoice | text | text + is_return flag | leading 'C' means a cancellation |

0 rows could not be converted and were dropped.


## Step 17 · Correct Inconsistent Data

| Non-product type | Lines removed |
|---|---|
| postage | 2,086 |
| dotcom postage | 1,425 |
| manual entry | 1,392 |
| carriage | 278 |
| discount | 173 |
| gift voucher | 101 |
| samples | 101 |
| bank charges | 100 |
| manual adjustment | 70 |
| Amazon fee | 36 |
| test product | 17 |
| charity commission | 16 |
| bad-debt adjustment | 6 |

These lines are money movements, not products a customer chose. Leaving them in would make a customer who paid postage look like a buyer of an extra item. 'Unspecified' country becomes 'Unknown' so it is not ranked as a country.


## Step 18 · Remove Irrelevant Features

| Column | Kept for modelling | Why |
|---|---|---|
| Invoice | yes | groups lines into purchases |
| StockCode | yes | counts distinct products |
| Description | no | free text naming the product; the code already identifies it |
| Quantity, Price | yes | spend and basket size |
| InvoiceDate | yes (as day number) | recency, tenure, label |
| Customer ID | yes | one model row per customer |
| Country | yes | categorical feature |

Description is dropped from the data passed on to Phase 4 (it stays in the cleaned CSV used by the sales panels). The clean rows must then pass these checks:

| Validation rule | Passed |
|---|---|
| price > 0 on every line | yes |
| quantity < 0 only on cancellations | yes |
| no non-product stock codes | yes |
| no duplicate lines | yes |
| dates inside Dec 2009 – Dec 2011 | yes |
| no blank descriptions | yes |

| Step | Rule | Rows before | Rows after | Removed | Values changed |
|---|---|---|---|---|---|
| 16 | R1: drop rows whose quantity, price or date is not a number, or with no invoice / stock code | 1,067,371 | 1,067,371 | 0 | 0 |
| 14 | R2: drop exact duplicate lines | 1,067,371 | 1,033,034 | 34,337 | 0 |
| 17 | R3: drop lines that are not merchandise (postage, fees, discounts, adjustments, tests, vouchers) | 1,033,034 | 1,027,233 | 5,801 | 0 |
| 17 | R9: country 'Unspecified' → 'Unknown'; extra spaces removed from descriptions | 1,027,233 | 1,027,233 | 0 | 750 |
| 15 | R4: drop lines with price ≤ 0 (free or written off: no sale) | 1,027,233 | 1,021,270 | 5,963 | 0 |
| 15 | R5: drop quantity ≤ 0 on a normal invoice (stock write-off) | 1,021,270 | 1,021,270 | 0 | 0 |
| 15 | R6: keep cancellations as returns with negative quantity (drop the few with positive quantity) | 1,021,270 | 1,021,270 | 0 | 0 |
| 13 | R7: blank Customer ID kept as a guest line (is_guest = 1) | 1,021,270 | 1,021,270 | 0 | 227,089 |
| 13 | R8: blank Description filled with the most common description of the same stock code | 1,021,270 | 1,021,270 | 0 | 0 |

| Item | Value |
|---|---|
| Rows before cleaning | 1,067,371 |
| Rows after cleaning | 1,021,270 |
| Removed | 46,101 (4.3%) |
| Customers (non-guest) | 5,875 |
| Net revenue | £18,926,847 |
