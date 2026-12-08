"""Product recommendations on the clean H&M purchase history, scored with MAP@12.

Task (same as the Kaggle competition the data comes from): for every customer who buys
in a given week, recommend 12 articles; score = MAP@12 against what they actually bought.

Input : ml/datasets/cleaned/hm/hm_transactions_clean.csv, hm_articles_clean.csv
Output: ml/models/product_recommendations/artifacts/recommendations.json   (served to the admin)
        ml/models/product_recommendations/reports/RECOMMENDATIONS.md          (results, readable)

Weeks (time-ordered, nothing from a scored week is used to make its predictions):
  history window : the 8 weeks before a cutoff
  tuning week    : 2020-09-09 to 2020-09-15  -> labels to TRAIN the rankers; 20% of these
                   customers are held out to CHOOSE the served method
  test week      : 2020-09-16 to 2020-09-22  -> reported only (the Kaggle week)

Methods, all scored on the same customers:
  baselines   1. best sellers of the last week          2. best sellers of the last 8 weeks
  rules       3. the customer's own recent items, then best sellers
              4. own items, then "bought together" items, then best sellers
  learned     5. Logistic Regression ranker   6. Gradient Boosting ranker
              Both re-rank the same candidates (own items + bought-together + best sellers)
              using features of the customer, the article and the pair. They are trained
              on the tuning week: label 1 if the customer bought the candidate that week.
All models are from scratch in NumPy (Application Control blocks scikit-learn here).

Run (after ml/data_cleaning/hm/step2_clean.py):
  backend/.venv/Scripts/python.exe ml/models/product_recommendations/train.py
"""

from __future__ import annotations

import csv
import json
import math
from datetime import date, timedelta
from itertools import permutations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CLEAN = ROOT / "ml" / "datasets" / "cleaned" / "hm"
OUT = ROOT / "ml" / "models" / "product_recommendations"
ART = OUT / "artifacts" / "recommendations.json"
REPORT = OUT / "reports" / "RECOMMENDATIONS.md"

K = 12
HISTORY_START = date(2020, 7, 15)
TUNE_START = date(2020, 9, 9)
TEST_START = date(2020, 9, 16)
END = date(2020, 9, 23)            # exclusive
HIST_DAYS = 56                     # 8 weeks of history before a cutoff
MAX_OWN = 30                       # own items kept per customer
N_PAIR = 12                        # bought-together partners kept per article
N_PAIR_CANDS = 24                  # bought-together candidates per customer
N_POP = 24                         # best-seller candidates
SEED = 42


def day_of(d: date) -> int:
    return (d - HISTORY_START).days


# ------------------------------------------------------------------------------ data
def load():
    """Transactions from HISTORY_START on (the file is in date order)."""
    art_index: dict[str, int] = {}
    cols = {k: [] for k in ("day", "cust", "art", "qty", "price")}
    day_cache: dict[str, int] = {}
    start = HISTORY_START.isoformat()
    with open(CLEAN / "hm_transactions_clean.csv", encoding="utf-8", newline="") as f:
        rd = csv.reader(f)
        h = next(rd)
        i_d, i_c, i_a, i_p, i_q = (h.index(k) for k in ("t_dat", "customer_idx", "article_id", "price", "quantity"))
        for r in rd:
            ds = r[i_d]
            if ds < start:
                continue
            d = day_cache.get(ds)
            if d is None:
                d = day_cache[ds] = (date.fromisoformat(ds) - HISTORY_START).days
            a = art_index.setdefault(r[i_a], len(art_index))
            cols["day"].append(d)
            cols["cust"].append(int(r[i_c]))
            cols["art"].append(a)
            cols["qty"].append(int(r[i_q]))
            cols["price"].append(float(r[i_p]))
    T = {"day": np.array(cols["day"], np.int32), "cust": np.array(cols["cust"], np.int64),
         "art": np.array(cols["art"], np.int64), "qty": np.array(cols["qty"], np.float64),
         "price": np.array(cols["price"])}
    return T, art_index


def article_names(art_index):
    want = {k: v for k, v in art_index.items()}
    names = {}
    with open(CLEAN / "hm_articles_clean.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            i = want.get(r["article_id"])
            if i is not None:
                names[i] = {"article_id": r["article_id"], "name": r["prod_name"], "type": r["product_type_name"],
                            "colour": r["colour_group_name"], "category": r["store_category"]}
    return names


# ------------------------------------------------------------------------- state
class State:
    """Everything known at a cutoff: popularity, bought-together pairs, customer history."""

    def __init__(self, T, n_art, cut: date, customers: np.ndarray):
        c = day_of(cut)
        hist = (T["day"] >= c - HIST_DAYS) & (T["day"] < c)
        wk = (T["day"] >= c - 7) & (T["day"] < c)
        wk2 = (T["day"] >= c - 14) & (T["day"] < c - 7)
        self.pop1 = np.bincount(T["art"][wk], weights=T["qty"][wk], minlength=n_art)
        self.pop2 = np.bincount(T["art"][wk2], weights=T["qty"][wk2], minlength=n_art)
        self.pop8 = np.bincount(T["art"][hist], weights=T["qty"][hist], minlength=n_art)
        self.top1 = np.argsort(-self.pop1, kind="stable")[:N_POP]
        self.top8 = np.argsort(-self.pop8, kind="stable")[:K]
        rank = np.empty(n_art)
        rank[np.argsort(-self.pop1, kind="stable")] = np.arange(n_art)
        self.rank1 = rank
        price_sum = np.bincount(T["art"][hist], weights=T["price"][hist], minlength=n_art)
        cnt = np.bincount(T["art"][hist], minlength=n_art)
        self.art_price = np.where(cnt > 0, price_sum / np.maximum(cnt, 1), np.nan)
        self.pairs = self._pairs(T, hist, n_art)
        self.hist = self._history(T, hist, c, customers, n_art)

    @staticmethod
    def _pairs(T, mask, n_art):
        """Bought together = same customer, same day. Count article pairs over the window."""
        cust, day, art = T["cust"][mask], T["day"][mask], T["art"][mask]
        order = np.lexsort((art, day, cust))
        cust, day, art = cust[order], day[order], art[order]
        key = cust * 1000 + day
        bounds = np.flatnonzero(np.diff(key)) + 1
        chunks, buf = [], []
        for basket in np.split(art, bounds):
            items = np.unique(basket)
            if 2 <= len(items) <= 20:
                buf.extend(a * n_art + b for a, b in permutations(items.tolist(), 2))
                if len(buf) > 2_000_000:
                    chunks.append(np.array(buf, np.int64))
                    buf = []
        chunks.append(np.array(buf, np.int64))
        keys, counts = np.unique(np.concatenate(chunks), return_counts=True)
        a, b = keys // n_art, keys % n_art
        order = np.lexsort((-counts, a))
        a, b, counts = a[order], b[order], counts[order]
        starts = np.flatnonzero(np.r_[True, np.diff(a) != 0])
        out = {}
        for s, e in zip(starts, np.r_[starts[1:], len(a)]):
            e = min(e, s + N_PAIR)
            out[int(a[s])] = (b[s:e], counts[s:e].astype(float))
        return out

    @staticmethod
    def _history(T, mask, c, customers, n_art):
        """Per target customer: own articles (most recent first) with count and days since."""
        m = mask & np.isin(T["cust"], customers)
        cust, art, day, qty, price = T["cust"][m], T["art"][m], T["day"][m], T["qty"][m], T["price"][m]
        key = cust * n_art + art
        uk, inv = np.unique(key, return_inverse=True)
        cnt = np.bincount(inv, weights=qty)
        last = np.full(len(uk), -1, np.int64)
        np.maximum.at(last, inv, day)
        uc, ua = uk // n_art, uk % n_art
        order = np.lexsort((-last, uc))
        uc, ua, cnt, last = uc[order], ua[order], cnt[order], last[order]
        avg_price = {}
        pc = np.unique(cust, return_inverse=True)
        sums = np.bincount(pc[1], weights=price)
        ns = np.bincount(pc[1])
        for cu, s_, n_ in zip(pc[0], sums, ns):
            avg_price[int(cu)] = s_ / n_
        out = {}
        starts = np.flatnonzero(np.r_[True, np.diff(uc) != 0])
        for s, e in zip(starts, np.r_[starts[1:], len(uc)]):
            e = min(e, s + MAX_OWN)
            out[int(uc[s])] = (ua[s:e], cnt[s:e], (c - last[s:e]).astype(float), avg_price[int(uc[s])],
                               int(ns[np.searchsorted(pc[0], uc[s])]))
        return out


# ----------------------------------------------------------------- candidates and features
FEATURES = ["own: times bought (log)", "own: days since bought (log)", "own: bought before",
            "bought-together score (log)", "article sales last week (log)", "article sales week before (log)",
            "article trend (last vs week before)", "article best-seller rank last week (log)",
            "customer lines in history (log)", "article price / customer's average price (log)",
            "from best sellers"]


def candidates(S: State, cust: int):
    """Candidate articles for one customer with their feature rows."""
    own = S.hist.get(cust)
    cand: dict[int, list] = {}
    n_lines, avg_p = 0, np.nan
    if own is not None:
        arts, cnts, since, avg_p, n_lines = own
        for a, c_, d_ in zip(arts.tolist(), cnts.tolist(), since.tolist()):
            cand[a] = [c_, d_, 0.0]
        pair_score: dict[int, float] = {}
        for a in arts[:10].tolist():
            p = S.pairs.get(a)
            if p is None:
                continue
            for b, w in zip(p[0].tolist(), p[1].tolist()):
                pair_score[b] = pair_score.get(b, 0.0) + w
        for b, w in sorted(pair_score.items(), key=lambda kv: -kv[1])[:N_PAIR_CANDS]:
            cand.setdefault(b, [0.0, 999.0, 0.0])[2] = w
    for a in S.top1.tolist():
        cand.setdefault(a, [0.0, 999.0, 0.0])
    pop_set = set(S.top1.tolist())
    arts = list(cand)
    rows = []
    for a in arts:
        c_, d_, w = cand[a]
        p1, p2 = S.pop1[a], S.pop2[a]
        price = S.art_price[a]
        rel = math.log(price / avg_p) if (n_lines and not np.isnan(price) and avg_p > 0) else 0.0
        rows.append([math.log1p(c_), math.log1p(min(d_, 999)), float(c_ > 0), math.log1p(w), math.log1p(p1),
                     math.log1p(p2), math.log1p(p1) - math.log1p(p2), math.log1p(S.rank1[a]),
                     math.log1p(n_lines), rel, float(a in pop_set)])
    return arts, rows


# -------------------------------------------------------------------------- metrics
def apk(pred, actual) -> float:
    if not actual:
        return 0.0
    hits, s = 0, 0.0
    for i, p in enumerate(pred[:K]):
        if p in actual and p not in pred[:i]:
            hits += 1
            s += hits / (i + 1)
    return s / min(len(actual), K)


def evaluate(recs: dict, truth: dict, customers) -> dict:
    ap = [apk(recs[c], truth[c]) for c in customers]
    hit = [len(set(recs[c][:K]) & truth[c]) > 0 for c in customers]
    rec = [len(set(recs[c][:K]) & truth[c]) / len(truth[c]) for c in customers]
    return {"map12": round(float(np.mean(ap)), 5), "hit_rate": round(float(np.mean(hit)), 4),
            "recall12": round(float(np.mean(rec)), 4), "customers": len(ap)}


def fill(lst, pop):
    out = list(dict.fromkeys(lst))
    for a in pop:
        if len(out) >= K:
            break
        if a not in out:
            out.append(a)
    return out[:K]


# --------------------------------------------------------------------------- rankers
class LogReg:
    name = "Logistic Regression ranker"

    def __init__(self, l2=1.0):
        self.l2 = l2

    def fit(self, X, y):
        self.mu, self.sd = X.mean(0), X.std(0)
        self.sd[self.sd == 0] = 1
        Z = np.hstack([np.ones((len(X), 1)), (X - self.mu) / self.sd])
        w = np.zeros(Z.shape[1])
        for _ in range(25):  # Newton's method (IRLS)
            p = 1 / (1 + np.exp(-Z @ w))
            g = Z.T @ (p - y) + self.l2 * np.r_[0, w[1:]]
            H = (Z * (p * (1 - p))[:, None]).T @ Z + self.l2 * np.diag(np.r_[0, np.ones(len(w) - 1)])
            step = np.linalg.solve(H, g)
            w -= step
            if np.abs(step).max() < 1e-6:
                break
        self.w = w
        return self

    def score(self, X):
        return np.hstack([np.ones((len(X), 1)), (X - self.mu) / self.sd]) @ self.w


class GBRanker:
    """Gradient boosting with logistic loss and histogram trees (Newton leaf values)."""

    name = "Gradient Boosting ranker"

    def __init__(self, n_estimators=150, learning_rate=0.1, max_depth=4, min_leaf=200, n_bins=32):
        self.n, self.lr, self.depth, self.min_leaf, self.n_bins = n_estimators, learning_rate, max_depth, min_leaf, n_bins

    def _bin(self, X):
        return np.stack([np.searchsorted(self.edges[j], X[:, j]) for j in range(X.shape[1])], 1).astype(np.int16)

    def _build(self, Xb, g, h, depth):
        G, H = g.sum(), h.sum()
        if depth == self.depth or len(g) < 2 * self.min_leaf:
            return {"v": float(-G / (H + 1e-6))}
        best = (1e-9, None, None)
        base = G * G / (H + 1e-6)
        for j in range(Xb.shape[1]):
            nb = len(self.edges[j]) + 1
            gs = np.cumsum(np.bincount(Xb[:, j], weights=g, minlength=nb))[:-1]
            hs = np.cumsum(np.bincount(Xb[:, j], weights=h, minlength=nb))[:-1]
            ns = np.cumsum(np.bincount(Xb[:, j], minlength=nb))[:-1]
            ok = (ns >= self.min_leaf) & (len(g) - ns >= self.min_leaf)
            if not ok.any():
                continue
            gain = np.where(ok, gs ** 2 / (hs + 1e-6) + (G - gs) ** 2 / (H - hs + 1e-6) - base, -1)
            b = int(gain.argmax())
            if gain[b] > best[0]:
                best = (gain[b], j, b)
        if best[1] is None:
            return {"v": float(-G / (H + 1e-6))}
        _, j, b = best
        m = Xb[:, j] <= b
        return {"j": j, "b": b, "l": self._build(Xb[m], g[m], h[m], depth + 1),
                "r": self._build(Xb[~m], g[~m], h[~m], depth + 1)}

    def _pred(self, node, Xb, idx, out):
        if "v" in node:
            out[idx] = node["v"]
            return
        m = Xb[idx, node["j"]] <= node["b"]
        self._pred(node["l"], Xb, idx[m], out)
        self._pred(node["r"], Xb, idx[~m], out)

    def fit(self, X, y):
        self.edges = [np.unique(np.quantile(X[:, j], np.linspace(0, 1, self.n_bins + 1)[1:-1])) for j in range(X.shape[1])]
        Xb = self._bin(X)
        p0 = y.mean()
        self.f0 = math.log(p0 / (1 - p0))
        F = np.full(len(y), self.f0)
        self.trees = []
        idx = np.arange(len(y))
        step = np.empty(len(y))
        for _ in range(self.n):
            p = 1 / (1 + np.exp(-F))
            tree = self._build(Xb, p - y, p * (1 - p), 0)
            self.trees.append(tree)
            self._pred(tree, Xb, idx, step)
            F += self.lr * step
        return self

    def score(self, X):
        Xb = self._bin(X)
        out = np.full(len(X), self.f0)
        step = np.empty(len(X))
        idx = np.arange(len(X))
        for t in self.trees:
            self._pred(t, Xb, idx, step)
            out += self.lr * step
        return out


# ----------------------------------------------------------------------- one week
def truth_for(T, start: date):
    m = (T["day"] >= day_of(start)) & (T["day"] < day_of(start) + 7)
    truth: dict[int, set] = {}
    for c, a in zip(T["cust"][m].tolist(), T["art"][m].tolist()):
        truth.setdefault(c, set()).add(a)
    return truth


def week_data(T, n_art, start: date):
    truth = truth_for(T, start)
    customers = np.array(sorted(truth), np.int64)
    S = State(T, n_art, start, customers)
    X, y, owner, arts_all = [], [], [], []
    for c in customers.tolist():
        arts, rows = candidates(S, c)
        X.extend(rows)
        y.extend(1.0 if a in truth[c] else 0.0 for a in arts)
        owner.extend([c] * len(arts))
        arts_all.extend(arts)
    return S, truth, customers, np.array(X), np.array(y), np.array(owner), np.array(arts_all)


def rule_recs(S: State, customers, with_pairs: bool):
    pop = S.top1.tolist()
    recs = {}
    for c in customers.tolist():
        own = S.hist.get(c)
        lst = own[0].tolist() if own is not None else []
        if with_pairs and own is not None:
            score: dict[int, float] = {}
            for a in own[0][:10].tolist():
                p = S.pairs.get(a)
                if p is not None:
                    for b, w in zip(p[0].tolist(), p[1].tolist()):
                        score[b] = score.get(b, 0.0) + w
            lst += [b for b, _ in sorted(score.items(), key=lambda kv: -kv[1])]
        recs[c] = fill(lst, pop)
    return recs


def ranked_recs(model, X, owner, arts, customers, pop):
    s = model.score(X)
    order = np.lexsort((-s, owner))
    o, a = owner[order], arts[order]
    starts = np.flatnonzero(np.r_[True, np.diff(o) != 0])
    recs = {}
    for st, e in zip(starts, np.r_[starts[1:], len(o)]):
        recs[int(o[st])] = fill(a[st:min(e, st + K)].tolist(), pop)
    for c in customers.tolist():
        recs.setdefault(c, fill([], pop))
    return recs


def all_methods(S, customers, X, owner, arts, models):
    recs = {
        "Best sellers, last week": {c: S.top1[:K].tolist() for c in customers.tolist()},
        "Best sellers, last 8 weeks": {c: S.top8.tolist() for c in customers.tolist()},
        "Own recent items, then best sellers": rule_recs(S, customers, False),
        "Own items + bought together, then best sellers": rule_recs(S, customers, True),
    }
    for m in models:
        recs[m.name] = ranked_recs(m, X, owner, arts, customers, S.top1.tolist())
    return recs


# ------------------------------------------------------------------------------ main
def main() -> None:
    print("Loading transactions from", HISTORY_START)
    T, art_index = load()
    n_art = len(art_index)
    names = article_names(art_index)
    print(f"  {len(T['day']):,} purchase lines, {n_art:,} articles")

    # 1 · tuning week: train rankers on 80% of its customers, choose on the other 20%
    print("Building tuning-week candidates …")
    S, truth, customers, X, y, owner, arts = week_data(T, n_art, TUNE_START)
    rng = np.random.default_rng(SEED)
    val_c = set(rng.choice(customers, len(customers) // 5, replace=False).tolist())
    is_val = np.array([o in val_c for o in owner.tolist()])
    cand_recall_tune = float(sum(len(set(arts[owner == c]) & truth[c]) for c in list(val_c)[:5000]) /
                             sum(len(truth[c]) for c in list(val_c)[:5000]))
    print(f"  {len(customers):,} customers, {len(y):,} candidates, {y.mean():.2%} positive")
    tr = ~is_val
    pos, neg = np.flatnonzero(tr & (y == 1)), np.flatnonzero(tr & (y == 0))
    keep = np.r_[pos, rng.choice(neg, min(len(neg), 20 * len(pos)), replace=False)]
    Xtr, ytr = X[keep], y[keep]
    print(f"  training rows {len(keep):,} (all positives + 20 negatives each)")
    models = [LogReg(1.0).fit(Xtr, ytr), GBRanker().fit(Xtr, ytr)]
    vc = np.array(sorted(val_c), np.int64)
    val_recs = all_methods(S, vc, X[is_val], owner[is_val], arts[is_val], models)
    val = {k: evaluate(v, truth, vc.tolist()) for k, v in val_recs.items()}
    for k, v in val.items():
        print(f"  validation  {k:48s} MAP@12 {v['map12']:.4f}")
    chosen = max(val, key=lambda k: val[k]["map12"])

    # 2 · test week: retrain on the whole tuning week, score everything once
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    keep = np.r_[pos, rng.choice(neg, 20 * len(pos), replace=False)]
    final = [LogReg(1.0).fit(X[keep], y[keep]), GBRanker().fit(X[keep], y[keep])]
    print("Building test-week candidates …")
    S2, truth2, cust2, X2, y2, owner2, arts2 = week_data(T, n_art, TEST_START)
    cand_recall = float(sum(len(set(arts2[owner2 == c]) & truth2[c]) for c in cust2[:5000].tolist()) /
                        sum(len(truth2[c]) for c in cust2[:5000].tolist()))
    test_recs = all_methods(S2, cust2, X2, owner2, arts2, final)
    with_hist = [c for c in cust2.tolist() if c in S2.hist]
    test = {}
    for k, v in test_recs.items():
        test[k] = evaluate(v, truth2, cust2.tolist())
        test[k]["map12_with_history"] = evaluate(v, truth2, with_hist)["map12"]
        test[k]["validation_map12"] = val[k]["map12"]
    best_baseline = max(list(test)[:2], key=lambda k: test[k]["map12"])
    print(f"\nTest week {TEST_START} to {END - timedelta(days=1)}: {len(cust2):,} customers "
          f"({len(with_hist):,} with history); candidate recall {cand_recall:.1%}")
    for k, v in sorted(test.items(), key=lambda kv: -kv[1]["map12"]):
        print(f"  {k:48s} MAP@12 {v['map12']:.4f}  hit {v['hit_rate']:.1%}  "
              f"(with history {v['map12_with_history']:.4f}){'   <- chosen on validation' if k == chosen else ''}")

    # 3 · explainability: LR coefficients and GB split counts
    lr = final[0]
    coefs = {f: round(float(w), 4) for f, w in zip(FEATURES, lr.w[1:])}
    split_counts = np.zeros(len(FEATURES))

    def walk(n):
        if "v" not in n:
            split_counts[n["j"]] += 1
            walk(n["l"])
            walk(n["r"])
    for t in final[1].trees:
        walk(t)

    # 4 · examples and bought-together pairs for the admin
    def art(a):
        n = names.get(int(a), {})
        return {"article_id": n.get("article_id", ""), "name": n.get("name", ""), "type": n.get("type", ""),
                "colour": n.get("colour", "")}
    served_recs = test_recs[chosen]
    examples = []
    picks = [c for c in with_hist if len(truth2[c]) >= 2 and len(set(served_recs[c]) & truth2[c]) >= 1][:200]
    for c in rng.choice(picks, min(4, len(picks)), replace=False).tolist():
        examples.append({
            "customer": f"customer #{c}",
            "recent_purchases": [art(a) for a in S2.hist[c][0][:6].tolist()],
            "recommended": [dict(art(a), bought=bool(a in truth2[c])) for a in served_recs[c]],
        })
    top_pairs = []
    seen = set()
    for a in S2.top1[:200].tolist():
        p = S2.pairs.get(a)
        if p is None or not len(p[0]):
            continue
        b, w = int(p[0][0]), float(p[1][0])
        key = tuple(sorted((a, b)))
        if key in seen or names.get(a, {}).get("name") == names.get(b, {}).get("name"):
            continue
        seen.add(key)
        top_pairs.append({"a": art(a), "b": art(b), "baskets": int(w)})
    top_pairs = sorted(top_pairs, key=lambda r: -r["baskets"])[:10]

    out = {
        "task": "recommend 12 articles per customer for the next week (H&M, MAP@12)",
        "dataset": "H&M Personalized Fashion Recommendations (Kaggle), cleaned by ml/data_cleaning",
        "served": chosen,
        "best_baseline": best_baseline,
        "weeks": {"history_days": HIST_DAYS, "tuning": [TUNE_START.isoformat(), (TEST_START - timedelta(days=1)).isoformat()],
                  "test": [TEST_START.isoformat(), (END - timedelta(days=1)).isoformat()]},
        "test_customers": len(cust2),
        "test_customers_with_history": len(with_hist),
        "candidate_recall": round(cand_recall, 4),
        "candidate_recall_tuning": round(cand_recall_tune, 4),
        "training_rows": int(len(keep)),
        "features": FEATURES,
        "results": test,
        "lift_vs_best_baseline": round(test[chosen]["map12"] / test[best_baseline]["map12"] - 1, 4),
        "logistic_coefficients": coefs,
        "gb_splits_per_feature": {f: int(n) for f, n in zip(FEATURES, split_counts)},
        "examples": examples,
        "bought_together": top_pairs,
        "trained_at": date.today().isoformat(),
    }
    ART.parent.mkdir(parents=True, exist_ok=True)
    ART.write_text(json.dumps(out, indent=1), encoding="utf-8")
    write_report(out)
    print(f"Saved {ART} and {REPORT}")


def write_report(o) -> None:
    r = o["results"]
    order = sorted(r, key=lambda k: -r[k]["map12"])
    md = [
        "# Product recommendations (H&M): MAP@12",
        "",
        f"Generated {o['trained_at']} by `ml/models/product_recommendations/train.py` from the clean transactions.",
        "",
        "- Task: recommend 12 articles to each customer who buys in the week; MAP@12 rewards the right articles "
        "near the top of the list (it is the H&M Kaggle competition metric).",
        f"- History: the {o['weeks']['history_days'] // 7} weeks before each cutoff. Rankers are trained on the tuning week "
        f"{o['weeks']['tuning'][0]} to {o['weeks']['tuning'][1]}; the served method is chosen on 20% of that "
        f"week's customers held out from training. Results below are the test week {o['weeks']['test'][0]} to "
        f"{o['weeks']['test'][1]}, scored once.",
        f"- Test week: {o['test_customers']:,} customers bought something; {o['test_customers_with_history']:,} "
        "of them had bought in the 8 weeks before (the rest can only get best sellers).",
        f"- Candidates per customer: own recent articles, articles bought together with them, last week's 24 "
        f"best sellers. {o['candidate_recall']:.1%} of what test-week customers bought was among their "
        "candidates, which caps what any re-ranker can reach.",
        "",
        "## Results on the test week",
        "",
        "| Method | MAP@12 | Hit rate (1+ right in 12) | Recall@12 | MAP@12, customers with history | Validation MAP@12 |",
        "|---|---|---|---|---|---|",
    ]
    for k in order:
        v = r[k]
        mark = " **(served)**" if k == o["served"] else ""
        md.append(f"| {k}{mark} | {v['map12']:.4f} | {v['hit_rate']:.1%} | {v['recall12']:.1%} | "
                  f"{v['map12_with_history']:.4f} | {v['validation_map12']:.4f} |")
    md += [
        "",
        f"Served: **{o['served']}**, chosen on the validation customers. Its MAP@12 is "
        f"{o['lift_vs_best_baseline']:+.0%} relative to the best baseline ({o['best_baseline']}).",
        "",
        "## What the ranker learned",
        "",
        "| Feature | Logistic coefficient (standardised) | Gradient Boosting splits |",
        "|---|---|---|",
        *[f"| {f} | {o['logistic_coefficients'][f]:+.3f} | {o['gb_splits_per_feature'][f]} |" for f in o["features"]],
        "",
        "## Bought together (last 8 weeks, same customer same day)",
        "",
        "| Article | Often bought with | Baskets |",
        "|---|---|---|",
        *[f"| {p['a']['name']} ({p['a']['type']}, {p['a']['colour']}) | {p['b']['name']} ({p['b']['type']}, "
          f"{p['b']['colour']}) | {p['baskets']} |" for p in o["bought_together"]],
        "",
        "## Limits",
        "",
        "- Customers with no purchases in the last 8 weeks only get best sellers; profile features (age, segment) "
        "could personalise them further.",
        "- Fashion repeat-buying is strong (sizes, basics), so 'own items' carries much of the signal; the "
        "ranker decides how far to trust it against trends.",
        "",
    ]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    main()
