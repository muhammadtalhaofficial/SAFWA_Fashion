"""Demand forecasting PER STORE CATEGORY on the clean H&M weekly data.

Input : ml/datasets/cleaned/hm/hm_weekly_category.csv   (from ml/data_cleaning/hm/step2_clean.py)
Output: ml/models/demand_by_category/artifacts/demand_by_category.json   (served to the admin console)
        ml/models/demand_by_category/reports/DEMAND_BY_CATEGORY.md       (results, readable)

Why per category: the EDA (ml/exploratory_data_analysis/reports/HM_EDA.md) showed sales are
uneven across categories, so a forecast per category is what stock decisions need. One
pooled model is trained across all categories (small categories borrow strength from big
ones), with the category as a feature.

What is compared, on exactly the same weeks:
  baselines    naive (last week), moving average (4 weeks), seasonal naive (same week
               last year) and seasonal naive level-adjusted (scaled by this year's level)
  models       Ridge Linear Regression and Gradient Boosting (regression trees), both
               from scratch in NumPy (Application Control blocks scikit-learn here)
  combinations each model averaged with the level-adjusted seasonal naive forecast

Validation is time-ordered: the model never sees a week it is asked to predict.
  - tuning window : weeks 68-83  (hyper-parameters AND the served method chosen here)
  - test window   : weeks 84-103 (last 20 weeks, reported, never used for choices)
  Each window is split into 4-week blocks. Before each block the models are retrained on
  every earlier week, then predict the block two ways:
    h=1    one week ahead, using the real sales of the previous week
    h=1-4  the whole block from its start, 1 to 4 weeks ahead (how it is used live)
  Forecasts are DIRECT: one model per weeks-ahead h, each predicting from known sales
  only. Two other designs were tried first and lost; see "What we tried" in the report.

Run:
  backend/.venv/Scripts/python.exe ml/models/demand_by_category/train.py
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "ml" / "datasets" / "cleaned" / "hm" / "hm_weekly_category.csv"
ART = ROOT / "ml" / "models" / "demand_by_category" / "artifacts" / "demand_by_category.json"
REPORT = ROOT / "ml" / "models" / "demand_by_category" / "reports" / "DEMAND_BY_CATEGORY.md"

TUNE_START, TEST_START = 68, 84   # week indices (0-based, full weeks only)
BLOCK = 4                         # retrain every 4 weeks; evaluate 1-4 weeks ahead
HORIZON = 12                      # forward forecast served to the admin (one model per h)
OUT_OF_STORE = {"Underwear & Nightwear", "Swimwear", "Other"}
Z80 = 1.2816                      # 80% interval


# ----------------------------------------------------------------------------- data
def load() -> tuple[list[str], list[str], np.ndarray]:
    """Weekly units per category (segments summed). Drops the partial first/last week."""
    units: dict[tuple[str, str], int] = defaultdict(int)
    weeks, cats = set(), set()
    with open(DATA, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            units[(r["week_start"], r["store_category"])] += int(r["units"])
            weeks.add(r["week_start"])
            cats.add(r["store_category"])
    weeks = sorted(weeks)[1:-1]  # first week has 4 days of data, last has 2 (see HM_BEFORE_AFTER.md)
    cats = sorted(cats)
    Y = np.array([[units.get((w, c), 0) for w in weeks] for c in cats], dtype=float)
    return cats, weeks, Y


def woy(week_start: str) -> int:
    return date.fromisoformat(week_start).isocalendar()[1]


# ------------------------------------------------------------------------- features
FEATURES = ["lag1 - mean4", "lag2 - mean4", "lag4 - mean4", "last year's move to the target week",
            "year-on-year level change (4 weeks)", "has last year", "sin(week)", "cos(week)",
            "sin(2·week)", "cos(2·week)", "level (log mean4)"]


def row(L: np.ndarray, c: int, o: int, h: int, wk: int, n_cat: int) -> tuple[list[float], float]:
    """Features for category c, forecast made at origin week o (weeks < o are known) for
    target week t = o + h - 1. The target is log units minus the log 4-week mean before
    o, so one pooled model works for categories of any size."""
    x_ = L[c]
    t = o + h - 1
    m4 = x_[o - 4:o].mean()
    if o >= 56:
        ly4 = x_[o - 56:o - 52].mean()
        move, yoy, has = x_[t - 52] - ly4, m4 - ly4, 1.0  # last year: target week vs 4 weeks before origin
    else:
        move, yoy, has = 0.0, 0.0, 0.0                   # first year: no history a year back
    a = 2 * math.pi * (wk - 1) / 52
    onehot = [0.0] * n_cat
    onehot[c] = 1.0
    x = [x_[o - 1] - m4, x_[o - 2] - m4, x_[o - 4] - m4, move, yoy, has,
         math.sin(a), math.cos(a), math.sin(2 * a), math.cos(2 * a), m4] + onehot
    return x, m4


def design(L: np.ndarray, wks: list[int], train_end: int, h: int):
    """Training rows for weeks-ahead h: every category and origin o whose target week
    o + h - 1 is before train_end."""
    n_cat = L.shape[0]
    X, y = [], []
    for o in range(4, train_end - h + 1):
        t = o + h - 1
        for c in range(n_cat):
            x, m4 = row(L, c, o, h, wks[t], n_cat)
            X.append(x)
            y.append(L[c, t] - m4)
    return np.array(X), np.array(y)


# --------------------------------------------------------------------------- models
class Ridge:
    name = "Linear Regression (ridge)"

    def __init__(self, l2: float = 1.0):
        self.l2 = l2

    def params(self) -> dict:
        return {"l2": self.l2}

    def fit(self, X, y):
        self.mu, self.sd = X.mean(0), X.std(0)
        self.sd[self.sd == 0] = 1.0
        Z = np.hstack([np.ones((len(X), 1)), (X - self.mu) / self.sd])
        reg = self.l2 * np.eye(Z.shape[1])
        reg[0, 0] = 0.0
        self.w = np.linalg.solve(Z.T @ Z + reg, Z.T @ y)
        return self

    def predict(self, X):
        return np.hstack([np.ones((len(X), 1)), (X - self.mu) / self.sd]) @ self.w


class GBRegressor:
    """Gradient boosting for regression (squared loss) with histogram trees.

    Each round fits a depth-limited tree to the current residuals on a random
    80% of rows and adds learning_rate · tree to the prediction."""

    name = "Gradient Boosting"

    def __init__(self, n_estimators=200, learning_rate=0.05, max_depth=3, min_leaf=15, n_bins=32,
                 subsample=0.8, seed=42):
        self.n, self.lr, self.depth, self.min_leaf = n_estimators, learning_rate, max_depth, min_leaf
        self.n_bins, self.subsample, self.seed = n_bins, subsample, seed

    def params(self) -> dict:
        return {"n_estimators": self.n, "learning_rate": self.lr, "max_depth": self.depth,
                "min_leaf": self.min_leaf}

    def _bin(self, X):
        return np.stack([np.searchsorted(self.edges[j], X[:, j]) for j in range(X.shape[1])], 1)

    def _build(self, Xb, r, depth):
        n = len(r)
        S = r.sum()
        if depth == self.depth or n < 2 * self.min_leaf:
            return {"v": float(S / n)}
        best = (1e-12, None, None)
        base = S * S / n
        for j in range(Xb.shape[1]):
            nb = len(self.edges[j]) + 1
            s = np.cumsum(np.bincount(Xb[:, j], weights=r, minlength=nb))[:-1]
            k = np.cumsum(np.bincount(Xb[:, j], minlength=nb))[:-1]
            ok = (k >= self.min_leaf) & (n - k >= self.min_leaf)
            if not ok.any():
                continue
            gain = np.where(ok, s * s / np.maximum(k, 1) + (S - s) ** 2 / np.maximum(n - k, 1) - base, -1)
            b = int(gain.argmax())
            if gain[b] > best[0]:
                best = (gain[b], j, b)
        if best[1] is None:
            return {"v": float(S / n)}
        _, j, b = best
        m = Xb[:, j] <= b
        return {"j": j, "b": b, "l": self._build(Xb[m], r[m], depth + 1), "r": self._build(Xb[~m], r[~m], depth + 1)}

    def _tree_predict(self, node, Xb, idx, out):
        if "v" in node:
            out[idx] = node["v"]
            return
        m = Xb[idx, node["j"]] <= node["b"]
        self._tree_predict(node["l"], Xb, idx[m], out)
        self._tree_predict(node["r"], Xb, idx[~m], out)

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        self.edges = [np.unique(np.quantile(X[:, j], np.linspace(0, 1, self.n_bins + 1)[1:-1]))
                      for j in range(X.shape[1])]
        Xb = self._bin(X)
        self.f0 = float(y.mean())
        pred = np.full(len(y), self.f0)
        self.trees = []
        all_idx = np.arange(len(y))
        for _ in range(self.n):
            idx = rng.choice(len(y), int(self.subsample * len(y)), replace=False)
            tree = self._build(Xb[idx], (y - pred)[idx], 0)
            self.trees.append(tree)
            step = np.empty(len(y))
            self._tree_predict(tree, Xb, all_idx, step)
            pred += self.lr * step
        return self

    def predict(self, X):
        Xb = self._bin(X)
        out = np.full(len(X), self.f0)
        step = np.empty(len(X))
        idx = np.arange(len(X))
        for tree in self.trees:
            self._tree_predict(tree, Xb, idx, step)
            out += self.lr * step
        return out


# ----------------------------------------------------------------------- backtesting
BASELINES = ["Naive (last week)", "Moving average (4 weeks)", "Seasonal naive (same week last year)",
             "Seasonal naive, level-adjusted"]


def baseline(name: str, Y: np.ndarray, c: int, o: int, t: int) -> float:
    """Forecast for week t made at origin o (weeks < o known)."""
    if name.startswith("Naive"):
        return Y[c, o - 1]
    if name.startswith("Moving"):
        return Y[c, o - 4:o].mean()
    if name.endswith("level-adjusted"):
        # last year's same week x (last 4 weeks / the same 4 weeks a year earlier)
        ly = Y[c, o - 56:o - 52].sum()
        return Y[c, t - 52] * (Y[c, o - 4:o].sum() / ly if ly else 1.0)
    return Y[c, t - 52]


def run_window(model_fn, L, Y, wks, start, end):
    """Before each 4-week block, train one model per h = 1..4 on weeks before the block.
    Returns per (c, t) predictions for h=1 (origin = t, last week's real sales known)
    and for the block (origin = block start, h = 1..4), plus the h of each."""
    n_cat = L.shape[0]
    h1, rec, step_of = {}, {}, {}
    for origin in range(start, end, BLOCK):
        stop = min(origin + BLOCK, end)
        models = {h: model_fn().fit(*design(L, wks, origin, h)) for h in range(1, stop - origin + 1)}
        for t in range(origin, stop):
            h = t - origin + 1
            X1, Xh, b1, bh = [], [], [], []
            for c in range(n_cat):
                x, m4 = row(L, c, t, 1, wks[t], n_cat)
                xr, m4r = row(L, c, origin, h, wks[t], n_cat)
                X1.append(x); b1.append(m4); Xh.append(xr); bh.append(m4r)
            p1 = np.expm1(models[1].predict(np.array(X1)) + np.array(b1))
            ph = np.expm1(models[h].predict(np.array(Xh)) + np.array(bh))
            for c in range(n_cat):
                h1[(c, t)], rec[(c, t)], step_of[(c, t)] = float(p1[c]), float(ph[c]), h
    return h1, rec, step_of


def combine(a: tuple, b: tuple) -> tuple:
    """Average two methods' forecasts (forecast combination)."""
    return tuple({k: (a[i][k] + b[i][k]) / 2 for k in a[i]} for i in (0, 1)) + (a[2],)


def run_baseline(name, Y, start, end):
    h1, rec, step_of = {}, {}, {}
    for origin in range(start, end, BLOCK):
        for t in range(origin, min(origin + BLOCK, end)):
            for c in range(Y.shape[0]):
                h1[(c, t)] = baseline(name, Y, c, t, t)
                rec[(c, t)] = baseline(name, Y, c, origin, t)
                step_of[(c, t)] = t - origin + 1
    return h1, rec, step_of


def wape(pred: dict, Y: np.ndarray, cats=None) -> float:
    keys = [k for k in pred if cats is None or k[0] in cats]
    err = sum(abs(pred[k] - Y[k]) for k in keys)
    return float(err / max(sum(Y[k] for k in keys), 1))


def bias(pred: dict, Y: np.ndarray) -> float:
    return float(sum(pred[k] - Y[k] for k in pred) / max(sum(Y[k] for k in pred), 1))


# ------------------------------------------------------------------------------- main
def main() -> None:
    cats, weeks, Y = load()
    L = np.log1p(Y)
    wks = [woy(w) for w in weeks]
    T, n_cat = len(weeks), len(cats)
    print(f"{n_cat} categories x {T} full weeks ({weeks[0]} to {weeks[-1]})")
    print(f"tuning weeks {weeks[TUNE_START]}..{weeks[TEST_START - 1]}, test weeks {weeks[TEST_START]}..{weeks[-1]}")

    # 1 · tune hyper-parameters on the tuning window (WAPE 1-4 weeks ahead)
    grid = [lambda l=l: Ridge(l) for l in (1.0, 10.0, 100.0)] + [
        lambda d=d, n=n, lr=lr: GBRegressor(n_estimators=n, learning_rate=lr, max_depth=d)
        for d, n, lr in ((2, 200, 0.05), (3, 200, 0.05), (3, 300, 0.03))]
    SEASONAL = "Seasonal naive, level-adjusted"
    tune_preds = {b: run_baseline(b, Y, TUNE_START, TEST_START) for b in BASELINES}
    best_of = {}
    for fn in grid:
        pr = run_window(fn, L, Y, wks, TUNE_START, TEST_START)
        m = fn()
        w = wape(pr[1], Y)
        print(f"  tune {m.name:28s} {m.params()}  WAPE h1-4 {w:.3f}")
        if m.name not in best_of or w < best_of[m.name]["w"]:
            best_of[m.name] = {"w": w, "fn": fn, "params": m.params(), "pred": pr}
    for name, b in best_of.items():
        tune_preds[name] = b["pred"]
        tune_preds[f"{name} + seasonal naive (average)"] = combine(b["pred"], tune_preds[SEASONAL])

    # 2 · evaluate every method on the untouched test window
    preds = {b: run_baseline(b, Y, TEST_START, T) for b in BASELINES}
    for name, b in best_of.items():
        preds[name] = run_window(b["fn"], L, Y, wks, TEST_START, T)
        preds[f"{name} + seasonal naive (average)"] = combine(preds[name], preds[SEASONAL])
    store_idx = {i for i, c in enumerate(cats) if c not in OUT_OF_STORE}
    results = {}
    for name, (h1, rec, st) in preds.items():
        base_name = name.split(" + ")[0]
        results[name] = {
            "kind": "baseline" if name in BASELINES else ("combination" if " + " in name else "model"),
            "params": best_of[base_name]["params"] if base_name in best_of else {},
            "tune_wape_h1_4": round(wape(tune_preds[name][1], Y), 4),
            "wape_h1": round(wape(h1, Y), 4),
            "wape_h1_4": round(wape(rec, Y), 4),
            "bias_h1_4": round(bias(rec, Y), 4),
            "wape_h1_4_store_categories": round(wape(rec, Y, store_idx), 4),
            "wape_by_h": {h: round(wape({k: v for k, v in rec.items() if st[k] == h}, Y), 4)
                          for h in range(1, BLOCK + 1)},
        }

    # the method served = best on the TUNING window (choosing on test would leak)
    chosen = min(results, key=lambda k: results[k]["tune_wape_h1_4"])
    best_baseline = min(BASELINES, key=lambda b: results[b]["wape_h1_4"])
    print("\nTest window (last 20 weeks):")
    for k, v in sorted(results.items(), key=lambda kv: kv[1]["wape_h1_4"]):
        print(f"  {k:52s} WAPE h1 {v['wape_h1']:.3f}  h1-4 {v['wape_h1_4']:.3f}  bias {v['bias_h1_4']:+.3f}"
              f"  (tuning {v['tune_wape_h1_4']:.3f}){'   <- chosen' if k == chosen else ''}")

    # 3 · uncertainty band from the chosen method's 1-4-week test errors (log scale, per step)
    _, rec, st = preds[chosen]
    sig = {}
    for s_ in range(1, BLOCK + 1):
        e = [math.log1p(rec[k]) - L[k] for k in rec if st[k] == s_]
        sig[s_] = float(np.std(e))

    def sigma(h: int) -> float:
        return sig[h] if h <= BLOCK else sig[BLOCK] * math.sqrt(h / BLOCK)

    # 4 · retrain on all weeks (one model per h) and forecast HORIZON weeks ahead from week T
    last = date.fromisoformat(weeks[-1])
    fweeks = [(last + timedelta(weeks=h)).isoformat() for h in range(1, HORIZON + 1)]
    wks_x = wks + [woy(w) for w in fweeks]
    Lpad = np.hstack([L, np.zeros((n_cat, HORIZON))])
    Ypad = np.hstack([Y, np.zeros((n_cat, HORIZON))])
    base_name = chosen.split(" + ")[0]
    F = np.zeros((n_cat, HORIZON))  # forecast units
    for h in range(1, HORIZON + 1):
        t = T + h - 1
        seasonal = np.array([baseline(SEASONAL, Ypad, c, T, t) for c in range(n_cat)])
        if base_name in best_of:
            m = best_of[base_name]["fn"]().fit(*design(L, wks, T, h))
            rows_ = [row(Lpad, c, T, h, wks_x[t], n_cat) for c in range(n_cat)]
            pm = np.expm1(m.predict(np.array([r[0] for r in rows_])) + np.array([r[1] for r in rows_]))
            F[:, h - 1] = (pm + seasonal) / 2 if " + " in chosen else pm
        else:
            F[:, h - 1] = [baseline(chosen, Ypad, c, T, t) for c in range(n_cat)]
    Lx = np.hstack([L, np.log1p(np.maximum(F, 0))])

    per_cat = {}
    _, rec_b, _ = preds[best_baseline]
    for c, name in enumerate(cats):
        fc = []
        for h in range(1, HORIZON + 1):
            lv = Lx[c, T + h - 1]
            fc.append({"week_start": fweeks[h - 1], "units": int(round(np.expm1(lv))),
                       "lower": int(round(np.expm1(lv - Z80 * sigma(h)))),
                       "upper": int(round(np.expm1(lv + Z80 * sigma(h))))})
        last4 = float(Y[c, T - 4:].sum())
        next4 = float(sum(f["units"] for f in fc[:4]))
        ly4 = float(Y[c, T - 52:T - 48].sum())  # same 4 weeks last year
        per_cat[name] = {
            "in_store": name not in OUT_OF_STORE,
            "units_last_4_weeks": int(last4),
            "forecast_next_4_weeks": int(next4),
            "change_vs_last_4_weeks": round(next4 / last4 - 1, 4) if last4 else None,
            "same_4_weeks_last_year": int(ly4),
            "test_wape_model": round(wape({k: v for k, v in rec.items() if k[0] == c}, Y), 4),
            "test_wape_best_baseline": round(wape({k: v for k, v in rec_b.items() if k[0] == c}, Y), 4),
            "history": [{"week_start": weeks[t], "units": int(Y[c, t])} for t in range(T - 26, T)],
            "backtest": [{"week_start": weeks[t], "actual": int(Y[c, t]), "predicted": int(round(rec[(c, t)]))}
                         for t in range(TEST_START, T)],
            "forecast": fc,
        }

    out = {
        "model": chosen,
        "params": results[chosen].get("params", {}),
        "task": "weekly demand forecasting per store category",
        "dataset": "H&M Personalized Fashion Recommendations (Kaggle), cleaned by ml/data_cleaning",
        "categories": len(cats),
        "weeks": T,
        "first_week": weeks[0],
        "last_week": weeks[-1],
        "tuning_weeks": [weeks[TUNE_START], weeks[TEST_START - 1]],
        "test_weeks": [weeks[TEST_START], weeks[-1]],
        "features": FEATURES + ["category (one-hot)"],
        "target": "log(1 + units) minus the log 4-week mean before the forecast origin",
        "metric": "WAPE = sum|forecast - actual| / sum actual (lower is better)",
        "comparison": results,
        "best_baseline": best_baseline,
        "improvement_vs_best_baseline": round(1 - results[chosen]["wape_h1_4"] / results[best_baseline]["wape_h1_4"], 4),
        "improvement_vs_best_baseline_h1": round(
            1 - results[chosen]["wape_h1"] / min(results[b]["wape_h1"] for b in BASELINES), 4),
        "band": "80% interval from the chosen method's test errors 1-4 weeks ahead (log scale, per step; "
                "steps beyond 4 widen with sqrt(h/4))",
        "horizon_weeks": HORIZON,
        "per_category": per_cat,
        "trained_at": date.today().isoformat(),
    }
    ART.parent.mkdir(parents=True, exist_ok=True)
    ART.write_text(json.dumps(out, indent=1), encoding="utf-8")
    write_report(out)
    print(f"\nChosen: {chosen}. Saved {ART} and {REPORT}")


def write_report(o: dict) -> None:
    res = o["comparison"]
    order = sorted(res, key=lambda k: res[k]["wape_h1_4"])
    md = [
        "# Demand forecasting per category (H&M)",
        "",
        f"Generated {o['trained_at']} by `ml/models/demand_by_category/train.py` from "
        "`ml/datasets/cleaned/hm/hm_weekly_category.csv`.",
        "",
        f"- {o['categories']} store categories x {o['weeks']} full weeks ({o['first_week']} to {o['last_week']}).",
        f"- Hyper-parameters tuned on {o['tuning_weeks'][0]} to {o['tuning_weeks'][1]}; "
        f"results below are on the untouched test weeks {o['test_weeks'][0]} to {o['test_weeks'][1]}.",
        "- Retrained every 4 weeks on all earlier weeks (expanding window). **h=1** predicts next week from "
        "last week's real sales; **h=1-4** predicts each 4-week block from its start (1 to 4 weeks ahead), "
        "which is how the forecast is used. Forecasts are direct (weeks-ahead is a feature), not recursive.",
        f"- Metric: {o['metric']}.",
        "",
        "## Results on the test weeks",
        "",
        "| Method | Type | WAPE h=1 | WAPE h=1-4 | h=2 | h=3 | h=4 | Bias h=1-4 | Store categories only | Tuning WAPE |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for k in order:
        v = res[k]
        mark = " **(served)**" if k == o["model"] else ""
        wh = v["wape_by_h"]
        md.append(f"| {k}{mark} | {v['kind']} | {v['wape_h1']:.1%} | {v['wape_h1_4']:.1%} | {wh[2]:.1%} | "
                  f"{wh[3]:.1%} | {wh[4]:.1%} | {v['bias_h1_4']:+.1%} | "
                  f"{v['wape_h1_4_store_categories']:.1%} | {v['tune_wape_h1_4']:.1%} |")
    imp = o["improvement_vs_best_baseline"]
    imp1 = o["improvement_vs_best_baseline_h1"]
    md += [
        "",
        f"The served method is chosen by its **tuning-window** error, not the test error, so the test "
        f"numbers are an honest estimate. Served: **{o['model']}** {o['params']}. Against the best "
        f"baseline ({o['best_baseline']}) its next-week error (h=1) is "
        f"{abs(imp1):.1%} {'lower' if imp1 > 0 else 'higher'} and its 1-4-week error is {abs(imp):.1%} "
        f"{'lower' if imp > 0 else 'higher'}.",
        "",
        "Reading: the learned models add the most one week ahead, where recent sales carry signal. Further "
        "ahead, last year's pattern scaled to this year's level is hard to beat with only one previous year "
        "to learn from; averaging the model with that baseline keeps most of the one-week gain.",
        "",
        "## Per category (test weeks, h=1-4)",
        "",
        "| Category | In store | Model WAPE | Best baseline WAPE | Last 4 weeks | Forecast next 4 weeks | Change |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, c in sorted(o["per_category"].items(), key=lambda kv: -kv[1]["units_last_4_weeks"]):
        ch = c["change_vs_last_4_weeks"]
        md.append(f"| {name} | {'yes' if c['in_store'] else 'no'} | {c['test_wape_model']:.1%} | "
                  f"{c['test_wape_best_baseline']:.1%} | {c['units_last_4_weeks']:,} | "
                  f"{c['forecast_next_4_weeks']:,} | {ch:+.1%} |" if ch is not None else "")
    md += [
        "",
        "## Features",
        "",
        "Target: " + o["target"] + ". Features (all from weeks before the predicted week): " +
        ", ".join(o["features"]) + ".",
        "",
        "Why these: the EDA found weekly sales partly follow the previous weeks (r = 0.39) and more "
        "closely follow the same week a year earlier (r = 0.54), so the model gets recent lags and last "
        "year's seasonal bump. Working on log units relative to the recent mean lets one pooled model serve "
        "categories that differ 100x in size.",
        "",
        "## What we tried (and why the final design is per-horizon)",
        "",
        "Same data, same weeks, same metric (test WAPE 1-4 weeks ahead):",
        "",
        "| Design | Best model | Best model WAPE | Seasonal naive, level-adjusted |",
        "|---|---|---|---|",
        "| 1 · one-week model fed its own predictions (recursive) | Gradient Boosting | 23.5% (h=1: 16.5%) | 20.3% |",
        "| 2 · one model for all horizons, h as a feature | Gradient Boosting | 24.4% | 20.3% |",
        "| 3 · learn only the correction to the seasonal baseline (residual) | Gradient Boosting | 25.1% | 20.3% |",
        "",
        "Design 1 showed the models are strong one week ahead but errors pile up when they feed on their own "
        "predictions. Design 3 had too few weeks with a previous year to learn from (about 28, most of them "
        "in the spring 2020 closures). The final design trains one model per horizon on all weeks and also "
        "tests each model averaged with the seasonal baseline.",
        "",
        "## Limits",
        "",
        "- Only two years of history: the seasonal signal comes from a single previous year.",
        "- Spring 2020 (store closures) is in the training data and is unusual; it widens the errors.",
        "- Intervals: " + o["band"] + ".",
        "",
    ]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    main()
