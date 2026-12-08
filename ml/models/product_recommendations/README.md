# 17 · Product recommendations (H&M, MAP@12)

Recommends 12 articles to each customer for the coming week, the task and metric of the
H&M Kaggle competition the data comes from. Served to the admin console (ML Analytics,
"Product recommendations") through `GET /api/ai/recommendations-model`.

```bash
backend/.venv/Scripts/python.exe ml/models/product_recommendations/train.py   # about 10 minutes
```

| File | What it is |
|---|---|
| [`train.py`](train.py) | candidates, features, baselines, rules, Logistic Regression and Gradient Boosting rankers (NumPy), MAP@12 |
| [`reports/RECOMMENDATIONS.md`](reports/RECOMMENDATIONS.md) | every method on the same test week, what the rankers learned, bought-together pairs |
| [`artifacts/recommendations.json`](artifacts/recommendations.json) | what the backend serves, with example customers |

## Method in short

1. **Candidates** per customer: their own articles from the last 8 weeks, articles often
   bought together with them (same customer, same day), and last week's 24 best sellers.
2. **Features** per customer and candidate: how often and how recently they bought it,
   bought-together score, the article's sales last week and the week before, trend, rank,
   price against the customer's usual price, customer activity.
3. **Rankers** score the candidates; the top 12 are recommended. Trained on the tuning week
   (2020-09-09 to 09-15; label = bought that week), the served method chosen on 20% of
   those customers held out from training.
4. **Test** on 2020-09-16 to 09-22 (68,927 buying customers), scored once.

## Result (test week)

| Method | MAP@12 |
|---|---|
| Logistic Regression ranker | 0.0285 |
| **Gradient Boosting ranker (served, chosen on validation)** | **0.0280** |
| Own items + bought together, then best sellers | 0.0267 |
| Own recent items, then best sellers | 0.0258 |
| Best sellers, last week | 0.0088 |
| Best sellers, last 8 weeks | 0.0049 |

The ranker is 3.2 times the best-seller baseline and above the hand-written rules. The two
rankers are within noise of each other on the test week; Gradient Boosting was ahead on the
validation customers, which is what decided it.
