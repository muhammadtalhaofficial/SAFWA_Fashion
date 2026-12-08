# UCI Online Retail II

- **Source:** UCI Machine Learning Repository. Chen, D. (2019). *Online Retail II*.
  https://doi.org/10.24432/C5CG6D
- **URL:** https://archive.ics.uci.edu/dataset/502/online+retail+ii
- **Licence:** CC BY 4.0 (free to use with attribution)
- **File:** `ml/datasets/raw/online+retail+ii/online_retail_II.xlsx` (45.6 MB, not in git),
  two sheets covering 1 December 2009 to 9 December 2011

## Contents

1,067,371 invoice lines from a UK online gift retailer, about 5,900 customers in 43 countries.

| Column | Meaning | Empty |
|---|---|---|
| Invoice | invoice number; a leading `C` marks a cancellation | 0 |
| StockCode, Description | the product | 0 / 4,382 |
| Quantity, Price | units and unit price (GBP) | 0 |
| InvoiceDate | Excel serial date | 0 |
| Customer ID | the customer | 243,007 |
| Country | the customer's country | 0 |

pandas and openpyxl are blocked on this machine, so the workbook is read with a small
standard-library reader (`ml/data_cleaning/online_retail/xlsx_reader.py`). An .xlsx file
is a zip of XML sheets.

## Target

The data has no label, so one is built from the dates. At a cutoff date, each customer is
described only by what they did before it, and the target is whether they **buy again in
the 90 days after it**. Lines without a Customer ID (227,089 after cleaning) are kept as
guest sales for the revenue panels, but can't be tied to a customer, so they are left out
of the customer table the model trains on.

## Where it is used

| Use | Code |
|---|---|
| Buy again model (11 phases) | `ml/pipelines/buy_again_online_retail/` |
| Cleaning | `ml/data_cleaning/online_retail/` |
| Sales by country (admin geography and sales panels) | `ml/analytics/sales_by_country/` |
