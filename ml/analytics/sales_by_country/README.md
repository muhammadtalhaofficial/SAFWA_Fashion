# 13 · Customer geography (UCI Online Retail II)

Revenue, customers and orders per country, shown in the admin (ML Analytics, "Revenue by country").
Served by `GET /api/ai/geography`.

```bash
backend/.venv/Scripts/python.exe -I ml/data_cleaning/online_retail/profile_and_clean.py   # clean (about 2 minutes)
backend/.venv/Scripts/python.exe -I ml/analytics/sales_by_country/aggregate.py                          # aggregate
```

Cleaning rules and counts: [`../../data_cleaning/online_retail/reports/RETAIL_BEFORE_AFTER.md`](../../data_cleaning/online_retail/reports/RETAIL_BEFORE_AFTER.md).

## Effect of cleaning on the admin figures

Before, the figures were computed on the raw rows: duplicate lines counted twice, postage, fees and
manual adjustments counted as sales, returns ignored. After, revenue is net of returns and covers
merchandise only.

| | Before (raw) | After (clean) |
|---|---|---|
| Total revenue | £20,814,292 | £18,927,399 |
| Identified customers | 5,942 | 5,875 |
| Countries ranked | 43 | 42 ('Unspecified' no longer ranked) |

| Country | Revenue before | Revenue after | Change |
|---|---|---|---|
| United Kingdom | £17,712,675 | £16,168,906 | -8.7% |
| EIRE | £664,432 | £603,117 | -9.2% |
| Netherlands | £554,232 | £546,095 | -1.5% |
| Germany | £431,262 | £374,574 | -13.1% |
| France | £356,945 | £293,431 | -17.8% |
| Australia | £169,968 | £166,282 | -2.2% |
| Switzerland | £101,011 | £92,918 | -8.0% |
| Spain | £109,179 | £84,812 | -22.3% |

Returns removed from revenue: £716,463. Guest purchases (no customer id) are
included in revenue: £2,568,806.
