# Product recommendations (H&M): MAP@12

Generated 2026-12-07 by `ml/models/product_recommendations/train.py` from the clean transactions.

- Task: recommend 12 articles to each customer who buys in the week; MAP@12 rewards the right articles near the top of the list (it is the H&M Kaggle competition metric).
- History: the 8 weeks before each cutoff. Rankers are trained on the tuning week 2020-09-09 to 2020-09-15; the served method is chosen on 20% of that week's customers held out from training. Results below are the test week 2020-09-16 to 2020-09-22, scored once.
- Test week: 68,927 customers bought something; 42,475 of them had bought in the 8 weeks before (the rest can only get best sellers).
- Candidates per customer: own recent articles, articles bought together with them, last week's 24 best sellers. 8.5% of what test-week customers bought was among their candidates, which caps what any re-ranker can reach.

## Results on the test week

| Method | MAP@12 | Hit rate (1+ right in 12) | Recall@12 | MAP@12, customers with history | Validation MAP@12 |
|---|---|---|---|---|---|
| Logistic Regression ranker | 0.0285 | 11.7% | 6.0% | 0.0406 | 0.0274 |
| Gradient Boosting ranker **(served)** | 0.0280 | 11.5% | 6.0% | 0.0415 | 0.0279 |
| Own items + bought together, then best sellers | 0.0267 | 10.5% | 5.6% | 0.0384 | 0.0259 |
| Own recent items, then best sellers | 0.0258 | 10.5% | 5.4% | 0.0369 | 0.0244 |
| Best sellers, last week | 0.0088 | 6.4% | 2.5% | 0.0093 | 0.0065 |
| Best sellers, last 8 weeks | 0.0049 | 4.4% | 1.6% | 0.0044 | 0.0044 |

Served: **Gradient Boosting ranker**, chosen on the validation customers. Its MAP@12 is +220% relative to the best baseline (Best sellers, last week).

## What the ranker learned

| Feature | Logistic coefficient (standardised) | Gradient Boosting splits |
|---|---|---|
| own: times bought (log) | +0.199 | 77 |
| own: days since bought (log) | -1.512 | 119 |
| own: bought before | -1.200 | 0 |
| bought-together score (log) | +0.287 | 248 |
| article sales last week (log) | +0.264 | 263 |
| article sales week before (log) | +0.213 | 273 |
| article trend (last vs week before) | +0.045 | 307 |
| article best-seller rank last week (log) | -0.092 | 165 |
| customer lines in history (log) | -0.109 | 323 |
| article price / customer's average price (log) | +0.077 | 364 |
| from best sellers | -0.263 | 1 |

## Bought together (last 8 weeks, same customer same day)

| Article | Often bought with | Baskets |
|---|---|---|
| STRONG HW seamless tights (Leggings/Tights, Black) | Bounce seamless Cropped LS (Top, Black) | 434 |
| Pluto RW slacks (1) (Trousers, Black) | Primo slacks (Trousers, Black) | 215 |
| Ohlsson (Sweater, Beige) | Vanessa (Unknown, White) | 145 |
| FF PI Haley dress (Dress, Off White) | FF PI Mary dress (Dress, Black) | 62 |
| Jackie cable vest (Sweater, Off White) | Nika vest (Sweater, Off White) | 49 |
| Pink HW barrel (Trousers, Light Beige) | Flirt mini (Sweater, Light Beige) | 47 |
| Danila (Cardigan, Beige) | Frill cable (Sweater, Beige) | 18 |

## Limits

- Customers with no purchases in the last 8 weeks only get best sellers; profile features (age, segment) could personalise them further.
- Fashion repeat-buying is strong (sizes, basics), so 'own items' carries much of the signal; the ranker decides how far to trust it against trends.
