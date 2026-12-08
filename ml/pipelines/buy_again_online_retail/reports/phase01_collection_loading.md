# Online Retail II customer repeat purchase · Phase 1: Data Collection & Loading

Script: [`phase01_collection_loading.py`](../phase01_collection_loading.py). Generated 2026-12-07 16:59 UTC.


## Step 1 · Dataset Collection

**Online Retail II** is published by the UCI Machine Learning Repository (Chen, 2019). It holds every invoice line of a UK online gift retailer from 1 December 2009 to 9 December 2011: about a million lines from roughly 5,900 customers in 43 countries.

| Item | Value |
|---|---|
| Source | https://archive.ics.uci.edu/dataset/502/online+retail+ii |
| Licence | CC BY 4.0 (free to use with attribution) |
| Citation | Chen, D. (2019). Online Retail II. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D |
| Why this dataset | real transaction history of a fashion-adjacent web shop; it lets SAFWA learn which customers are likely to come back, and feeds the sales and geography panels of the admin console |


## Step 2 · Data Uploading

| Item | Value |
|---|---|
| File in project | ml/datasets/raw/online+retail+ii/online_retail_II.xlsx |
| Format | Excel workbook (.xlsx), two sheets: 2009-2010 and 2010-2011 |
| File size | 45.6 MB |
| SHA-256 | bcbe73b35f5b7bab… |
| Kept out of git | yes, ml/datasets/raw/ is in .gitignore |


## Step 3 · Data Loading

Read 1,067,371 lines in 123 s. openpyxl and pandas are blocked on this machine, so the workbook is read with a small reader built on the standard library (`ml/data_cleaning/online_retail/xlsx_reader.py`: an .xlsx file is a zip of XML sheets). The data is kept column by column to save memory.

| Sheet | Lines |
|---|---|
| sheet 1 (sheet1.xml) | 525,461 |
| sheet 2 (sheet2.xml) | 541,910 |


## Step 4 · Data Inspection

| Item | Value |
|---|---|
| Rows (invoice lines) | 1,067,371 |
| Columns | 8 |
| Pickled size | 72.9 MB |

| Column | Looks like | Non-empty | Empty | Distinct values | Example |
|---|---|---|---|---|---|
| Invoice | text | 1,067,371 | 0 | 53,628 | 489434 |
| StockCode | text | 1,067,371 | 0 | 5,305 | 85048 |
| Description | text | 1,062,989 | 4,382 | 5,698 | 15CM CHRISTMAS GLASS BALL 20 LIGHTS |
| Quantity | text | 1,067,371 | 0 | 1,057 | 12 |
| InvoiceDate | text | 1,067,371 | 0 | 47,635 | 40148.322916666664 |
| Price | text | 1,067,371 | 0 | 2,807 | 6.95 |
| Customer ID | text | 824,364 | 243,007 | 5,942 | 13085 |
| Country | text | 1,067,371 | 0 | 43 | United Kingdom |

Everything arrives as text from the XML; dates are Excel serial numbers (days since 1899-12-30). Phase 3 converts the types.


## Step 5 · Data Understanding

| Column | Meaning | Role | Why |
|---|---|---|---|
| Invoice | invoice number; a leading 'C' means a cancellation (return) | grouping key | defines a purchase (basket) |
| StockCode | product code; a few codes are postage, fees or adjustments | cleaning | used to drop non-products |
| Description | product name | descriptive | not used by the model |
| Quantity | units on the line; negative on cancellations | input (aggregated) | basket size, returns |
| InvoiceDate | date and time of the invoice (Excel serial number) | input (aggregated) + target | recency, tenure, and whether the customer comes back |
| Price | unit price in pounds sterling | input (aggregated) | spend |
| Customer ID | customer number; empty for guest checkouts | grouping key | one model row per customer |
| Country | customer's country | input | UK and overseas customers behave differently |

**Task.** The data has no ready-made label, so one is defined from the dates: take a **cutoff date**, describe each customer only by what they did *before* it (how recently, how often, how much, returns, country...), and predict **whether they buy again in the 90 days after it**. This is binary classification and a standard customer-retention problem: the shop can send a voucher to customers predicted not to return. Phase 4 builds the customer table and the label.
