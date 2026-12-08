# UCI Online Retail II: before and after cleaning

Generated 2026-12-07T15:04:05Z by [`profile_and_clean.py`](../profile_and_clean.py).
This dataset feeds the admin's **Revenue by country** panel (`ml/analytics/sales_by_country`).

## Summary

| Measure | Raw | Clean |
|---|---|---|
| Rows | 1,067,371 | 1,021,272 |
| Exact duplicate rows | 34,335 | 0 |
| Unparseable quantity or price | 0 | 0 |
| Non-merchandise lines (postage, fees, adjustments...) | 5,913 | 0 |
| Lines with price 0 or below | 6,207 | 0 |
| Lines with quantity 0 or below (returns after cleaning) | 22,950 | 17,915 |
| Cancellation lines | 19,494 | 17,915 |
| Country 'Unspecified' | 756 | 0 |
| Countries | 43 | 43 |
| Distinct customers | 5,942 | 5,875 |
| Sum of quantity x price | £19,287,251 | £18,927,399 |

Missing values per column:

| Column | Raw | Clean |
|---|---|---|
| Invoice | 0 | 0 |
| StockCode | 0 | 0 |
| Description | 4,382 | 0 |
| Quantity | 0 | 0 |
| InvoiceDate | 0 | 0 |
| Price | 0 | 0 |
| Customer ID | 243,007 | 227,089 (guest purchases, kept and flagged) |
| Country | 0 | 0 |

## Rules applied, in order

| Rule | What | Rows before | Rows after | Removed | Values changed |
|---|---|---|---|---|---|
| R1 | drop rows with no invoice / stock code or a non-numeric quantity or price | 1,067,371 | 1,067,371 | 0 | 0 |
| R2 | drop exact duplicate rows (the same line entered twice) | 1,067,371 | 1,033,036 | 34,335 | 0 |
| R3 | drop non-merchandise lines (postage, fees, discounts, manual and bad-debt adjustments, tests, vouchers) | 1,033,036 | 1,027,235 | 5,801 | 0 |
| R4 | drop lines with price 0 or below (free or write-off lines, no sale value) | 1,027,235 | 1,021,272 | 5,963 | 0 |
| R5 | drop quantity 0 or below on a non-cancelled invoice (stock write-offs) | 1,021,272 | 1,021,272 | 0 | 0 |
| R6 | keep cancellation invoices (C...) as returns with negative quantity; revenue becomes net of returns (cancellations with a positive quantity are dropped) | 1,021,272 | 1,021,272 | 0 | 0 |
| R7 | missing Customer ID kept as a guest purchase (is_guest = 1): counted in revenue, not in customer counts | 1,021,272 | 1,021,272 | 0 | 227,089 |
| R8 | missing Description filled with the most common description of the same stock code | 1,021,272 | 1,021,272 | 0 | 0 |
| R9 | country 'Unspecified' relabelled 'Unknown' (kept in totals, not ranked as a country) | 1,021,272 | 1,021,272 | 0 | 750 |
| R10 | InvoiceDate converted from Excel serial numbers to timestamps | 1,021,272 | 1,021,272 | 0 | 1,021,272 |

Non-merchandise lines removed by R3: postage 2,086, dotcom postage 1,425, manual entry 1,392, carriage 278, discount 173, gift voucher 101, samples 101, bank charges 100, manual adjustment 70, Amazon fee 36, test product 17, charity commission 16, bad-debt adjustment 6.

## Why each choice

- **Duplicates (R2):** identical in every column, including the time to the minute, so the same line was entered twice. Counting it twice inflates units and revenue. Some may be the same item scanned twice in one order, which the file cannot tell apart; this is the usual treatment of this dataset, and it touches 3.2% of rows.
- **Non-merchandise (R3):** postage, Amazon fees and bad-debt adjustments are money movements, not product sales. Left in, a single bad-debt adjustment or Amazon fee line swings a country's revenue.
- **Price 0 or below (R4) and write-offs (R5):** no sale took place.
- **Returns (R6):** cancellations are kept with their negative quantity, so revenue is net of returns. Returns after cleaning come to £716,463.
- **Guests (R7):** 22% of lines have no customer id. Dropping them would remove real sales, so they stay in revenue (£2,568,806) and are left out of customer counts only.
- **Descriptions (R8):** no blank descriptions were left by this point: all 4,382 blank ones were on zero-price lines already removed by R4. Descriptions are not used in any figure.
- **'Unspecified' country (R9):** kept in totals but labelled 'Unknown' so it is not ranked as a market.

Clean data covers 2009-12-01 07:45 to 2011-12-09 12:50.
