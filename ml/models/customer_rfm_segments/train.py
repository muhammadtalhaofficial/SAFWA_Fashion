"""Customer segmentation: RFM K-Means on the clean H&M purchase history.

Input : ml/datasets/cleaned/hm/hm_customer_features.csv  (ml/data_cleaning/hm/step4_customer_features.py)
Output: ml/models/customer_rfm_segments/artifacts/customer_segments.json   (served to the admin)
        ml/models/customer_rfm_segments/reports/CUSTOMER_SEGMENTS.md          (results, readable)
        ml/models/customer_rfm_segments/charts/*.svg

Clustering features (all measured BEFORE the cutoff 2020-08-24):
  recency    days since last purchase         log(1 + x)   (EDA: very skewed)
  frequency  shopping days                    log(1 + x)
  monetary   total spend                      log(1 + x)
  then standardised (mean 0, std 1) so none dominates the distances.
Age and online share describe the segments afterwards. Clustering on them as well was
tried and was worse (see FEATURE_SETS and the report): online share is mostly exactly
0 or 1 for one-time buyers, so it split customers by channel instead of by value.

Choosing k (2..8), K-Means from scratch with k-means++ seeding:
  - silhouette (on a 6,000-customer sample): how well separated the groups are
  - Davies-Bouldin: lower is better
  - inertia (elbow)
  - stability: adjusted Rand index between runs with different seeds (same k)
  Rule: among k = 3..8 (2 groups are too coarse to act on) whose stability ARI >= 0.9,
  take the highest silhouette.

Are the segments useful? The 4 weeks AFTER the cutoff were never used for training. We
check how differently the segments behave in those weeks (share who bought again), and
compare against classic rule-based RFM scoring (quintile scores R+F+M cut into the same
number of groups). The measure is eta squared: the share of the variance in "bought in
the next 4 weeks" explained by the grouping.

Run:
  backend/.venv/Scripts/python.exe ml/models/customer_rfm_segments/train.py
"""

from __future__ import annotations

import csv
import json
import math
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "ml" / "datasets" / "cleaned" / "hm" / "hm_customer_features.csv"
OUT_DIR = ROOT / "ml" / "models" / "customer_rfm_segments"
ART = OUT_DIR / "artifacts" / "customer_segments.json"
REPORT = OUT_DIR / "reports" / "CUSTOMER_SEGMENTS.md"
CHARTS = OUT_DIR / "charts"

FEATURE_SETS = {
    "R, F, M": ["recency", "frequency", "monetary"],
    "R, F, M + age": ["recency", "frequency", "monetary", "age"],
    "R, F, M + age + online share": ["recency", "frequency", "monetary", "age", "online"],
}
SERVED_SET = "R, F, M"
FEATURES = ["recency (log days)", "frequency (log shopping days)", "monetary (log spend)"]
K_RANGE = range(2, 9)
SEEDS = (1, 2, 3)
SIL_SAMPLE = 6000
SEED = 42
INK, GREY, LIGHT = "#1a1714", "#737373", "#e5e5e5"
SHADES = ["#1a1714", "#525252", "#8a8a8a", "#b5b5b5", "#3d3d3d", "#6e6e6e", "#a0a0a0", "#cfcfcf"]
MARKERS = ["circle", "square", "triangle", "diamond", "circle", "square", "triangle", "diamond"]


# ------------------------------------------------------------------------------ data
def load():
    cols = {k: [] for k in ("recency_days", "visits", "spend", "age", "online_share",
                            "bought_next_4w", "spend_next_4w", "visits_last_8w")}
    with open(DATA, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            for k in cols:
                cols[k].append(float(r[k]))
    return {k: np.array(v) for k, v in cols.items()}


def feature_matrix(d, names=FEATURE_SETS[SERVED_SET]):
    cols = {"recency": np.log1p(d["recency_days"]), "frequency": np.log1p(d["visits"]),
            "monetary": np.log1p(d["spend"] * 100), "age": d["age"], "online": d["online_share"]}
    raw = np.column_stack([cols[n] for n in names])
    mu, sd = raw.mean(0), raw.std(0)
    return (raw - mu) / sd, mu, sd


def select_k(X, ks, sil_idx, ari_idx, verbose=False):
    """Run K-Means for each k (3 seeds), score it, and apply the k rule."""
    table, runs = [], {}
    for k in ks:
        res = [kmeans(X, k, s) for s in SEEDS]
        best = min(res, key=lambda r: r[2])
        stab = float(np.mean([ari(res[0][1][ari_idx], res[i][1][ari_idx]) for i in (1, 2)]))
        row = {"k": k, "inertia": round(best[2], 1),
               "silhouette": round(silhouette(X[sil_idx], best[1][sil_idx], k), 4),
               "davies_bouldin": round(davies_bouldin(X, best[1], best[0]), 4),
               "stability_ari": round(stab, 4)}
        table.append(row)
        runs[k] = best
        if verbose:
            print(f"  k={k}: silhouette {row['silhouette']:.3f}  DB {row['davies_bouldin']:.3f}  "
                  f"stability {row['stability_ari']:.3f}  inertia {row['inertia']:,.0f}")
    ok = [r for r in table if r["k"] >= 3 and r["stability_ari"] >= 0.9] or [r for r in table if r["k"] >= 3]
    return max(ok, key=lambda r: r["silhouette"])["k"], table, runs


# ---------------------------------------------------------------------------- K-Means
def sq_dist(X, C):
    return (X * X).sum(1)[:, None] - 2 * X @ C.T + (C * C).sum(1)[None, :]


def kmeans(X, k, seed, iters=60, tol=1e-5):
    """Lloyd's algorithm with k-means++ seeding (seeded on a 100k sample for speed)."""
    rng = np.random.default_rng(seed)
    S = X[rng.choice(len(X), min(100_000, len(X)), replace=False)]
    C = [S[rng.integers(len(S))]]
    d2 = ((S - C[0]) ** 2).sum(1)
    for _ in range(1, k):
        C.append(S[rng.choice(len(S), p=d2 / d2.sum())])
        d2 = np.minimum(d2, ((S - C[-1]) ** 2).sum(1))
    C = np.array(C)
    prev = np.inf
    for _ in range(iters):
        D = sq_dist(X, C)
        lab = D.argmin(1)
        inertia = float(D[np.arange(len(X)), lab].sum())
        cnt = np.bincount(lab, minlength=k)
        sums = np.stack([np.bincount(lab, weights=X[:, f], minlength=k) for f in range(X.shape[1])], 1)
        nz = cnt > 0
        C[nz] = sums[nz] / cnt[nz, None]
        if prev - inertia < tol * prev:
            break
        prev = inertia
    D = sq_dist(X, C)
    lab = D.argmin(1)
    return C, lab, float(D[np.arange(len(X)), lab].sum())


def silhouette(X, lab, k):
    """Mean silhouette, exact on the given (sampled) points, computed in chunks."""
    n = len(X)
    s = np.zeros(n)
    counts = np.bincount(lab, minlength=k).astype(float)
    for a in range(0, n, 1000):
        D = np.sqrt(np.maximum(sq_dist(X[a:a + 1000], X), 0))
        sums = np.stack([D[:, lab == j].sum(1) for j in range(k)], 1)
        own = lab[a:a + 1000]
        idx = np.arange(len(own))
        a_ = sums[idx, own] / np.maximum(counts[own] - 1, 1)
        other = sums / np.maximum(counts, 1)
        other[idx, own] = np.inf
        b_ = other.min(1)
        s[a:a + 1000] = (b_ - a_) / np.maximum(a_, b_)
    return float(s.mean())


def davies_bouldin(X, lab, C):
    k = len(C)
    spread = np.array([np.sqrt(((X[lab == j] - C[j]) ** 2).sum(1)).mean() for j in range(k)])
    dc = np.sqrt(np.maximum(sq_dist(C, C), 1e-12))
    r = (spread[:, None] + spread[None, :]) / dc
    np.fill_diagonal(r, -np.inf)
    return float(r.max(1).mean())


def ari(a, b):
    """Adjusted Rand index between two labelings."""
    ka, kb = a.max() + 1, b.max() + 1
    cont = np.bincount(a * kb + b, minlength=ka * kb).reshape(ka, kb).astype(float)
    comb = lambda x: x * (x - 1) / 2
    sij = comb(cont).sum()
    sa, sb = comb(cont.sum(1)).sum(), comb(cont.sum(0)).sum()
    exp = sa * sb / comb(cont.sum())
    return float((sij - exp) / (0.5 * (sa + sb) - exp))


def eta_squared(y, groups):
    """Share of the variance of y explained by group membership."""
    total = ((y - y.mean()) ** 2).sum()
    between = sum(((groups == g).sum() * (y[groups == g].mean() - y.mean()) ** 2) for g in np.unique(groups))
    return float(between / total)


def rfm_score_groups(d, k):
    """Classic rule-based RFM: quintile scores 1-5 for R (recent = 5), F, M; the sum
    (3..15) is cut into k groups of about equal size."""
    def quint(x, reverse=False):
        r = np.argsort(np.argsort(x + np.random.default_rng(0).random(len(x)) * 1e-9))
        q = (r * 5 // len(x)) + 1
        return 6 - q if reverse else q
    score = quint(d["recency_days"], reverse=True) + quint(d["visits"]) + quint(d["spend"])
    edges = np.quantile(score, np.linspace(0, 1, k + 1)[1:-1])
    return np.searchsorted(edges, score, side="right")


# --------------------------------------------------------------------------- labels
def describe_segment(p, overall):
    rec = p["median_recency_days"]
    activity = "Active" if rec <= 30 else ("Cooling" if rec <= 120 else "Lapsed")
    if p["median_visits"] >= overall["visits_q75"]:
        value = "frequent high spenders"
    elif p["median_visits"] >= overall["visits_median"]:
        value = "regular buyers"
    else:
        value = "occasional buyers"
    age = "under 30" if p["median_age"] < 30 else ("45 and over" if p["median_age"] >= 45 else "30 to 44")
    channel = "mostly online" if p["median_online_share"] >= 0.8 else (
        "mostly in store" if p["median_online_share"] <= 0.3 else "online and in store")
    if activity == "Active" and value == "frequent high spenders":
        action = "Protect: early access and new-in alerts; no discount needed."
    elif activity == "Active":
        action = "Grow: personalised recommendations to win a second and third purchase."
    elif activity == "Cooling" and value != "occasional buyers":
        action = "Re-engage now: personalised picks before they lapse."
    elif activity == "Cooling":
        action = "Light-touch reminders of best sellers in their categories."
    elif value != "occasional buyers":
        action = "Win back: targeted offer and new-in picks; they bought regularly before."
    else:
        action = "Low-cost reminders only; most will not return."
    return f"{activity} {value}, {age}", channel, action


# --------------------------------------------------------------------------- charts
def svg(name, w, h, title, body):
    CHARTS.mkdir(parents=True, exist_ok=True)
    (CHARTS / name).write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="Helvetica, Arial, sans-serif">'
        f'<rect width="{w}" height="{h}" fill="#fff"/><text x="16" y="26" font-size="15" font-weight="600" '
        f'fill="{INK}">{title}</text>{body}</svg>', encoding="utf-8")
    return f"../charts/{name}"


def chart_k(table, chosen):
    w, h, l, r, t, b = 900, 300, 60, 60, 50, 40
    ks = [row["k"] for row in table]
    x = lambda k: l + (k - ks[0]) * (w - l - r) / (ks[-1] - ks[0])
    sil = [row["silhouette"] for row in table]
    ine = [row["inertia"] for row in table]
    ys = lambda v: t + (1 - (v - min(sil)) / (max(sil) - min(sil) or 1)) * (h - t - b)
    yi = lambda v: t + (1 - (v - min(ine)) / (max(ine) - min(ine) or 1)) * (h - t - b)
    body = "".join(f'<text x="{x(k):.1f}" y="{h - 14}" font-size="11" text-anchor="middle" fill="{GREY}">k={k}</text>'
                   for k in ks)
    body += f'<line x1="{x(chosen):.1f}" x2="{x(chosen):.1f}" y1="{t}" y2="{h - b}" stroke="{LIGHT}" stroke-width="10"/>'
    body += '<polyline points="' + " ".join(f"{x(k):.1f},{ys(v):.1f}" for k, v in zip(ks, sil)) + \
            f'" fill="none" stroke="{INK}" stroke-width="2"/>'
    body += '<polyline points="' + " ".join(f"{x(k):.1f},{yi(v):.1f}" for k, v in zip(ks, ine)) + \
            f'" fill="none" stroke="{GREY}" stroke-width="2" stroke-dasharray="6 4"/>'
    for k, v in zip(ks, sil):
        body += f'<circle cx="{x(k):.1f}" cy="{ys(v):.1f}" r="3.5" fill="{INK}"/>' \
                f'<text x="{x(k):.1f}" y="{ys(v) - 8:.1f}" font-size="10" text-anchor="middle" fill="{INK}">{v:.3f}</text>'
    body += (f'<text x="{w - 16}" y="26" font-size="11" text-anchor="end" fill="{INK}">solid: silhouette (higher is better)'
             f'</text><text x="{w - 16}" y="42" font-size="11" text-anchor="end" fill="{GREY}">dashed: inertia (elbow)</text>')
    return svg("01_choosing_k.svg", w, h, f"Choosing the number of segments (chosen k = {chosen})", body)


def chart_scatter(P, lab, names):
    w, h, pad = 900, 520, 50
    x0, x1 = np.percentile(P[:, 0], [1, 99])
    y0, y1 = np.percentile(P[:, 1], [1, 99])
    X = lambda v: pad + (v - x0) / (x1 - x0) * (w - 2 * pad - 260)
    Y = lambda v: 50 + (1 - (v - y0) / (y1 - y0)) * (h - 100)
    body = ""
    for i in range(len(P)):
        px, py = P[i]
        if not (x0 <= px <= x1 and y0 <= py <= y1):
            continue
        j = lab[i]
        body += f'<circle cx="{X(px):.1f}" cy="{Y(py):.1f}" r="2" fill="{SHADES[j]}" fill-opacity="0.55"/>'
    for j, nm in enumerate(names):
        m = lab == j
        cx, cy = P[m, 0].mean(), P[m, 1].mean()
        body += (f'<circle cx="{X(cx):.1f}" cy="{Y(cy):.1f}" r="9" fill="#fff" stroke="{INK}" stroke-width="2"/>'
                 f'<text x="{X(cx):.1f}" y="{Y(cy) + 4:.1f}" font-size="11" font-weight="600" text-anchor="middle" '
                 f'fill="{INK}">{j + 1}</text>')
        body += (f'<rect x="{w - 290}" y="{60 + j * 24}" width="12" height="12" fill="{SHADES[j]}"/>'
                 f'<text x="{w - 272}" y="{70 + j * 24}" font-size="11" fill="{INK}">{j + 1}. {nm}</text>')
    body += (f'<text x="{pad}" y="{h - 14}" font-size="11" fill="{GREY}">PCA component 1 (mostly frequency and spend)'
             f'</text>')
    return svg("02_segments_pca.svg", w, h, "Customers in the first two principal components, by segment", body)


def chart_future(segs, overall_rate):
    w, l, r, t, row = 900, 330, 90, 50, 30
    h = t + row * len(segs) + 30
    vmax = max(s["bought_next_4w_pct"] for s in segs) * 1.1
    body = ""
    for i, s in enumerate(segs):
        y = t + i * row
        bw = (w - l - r) * s["bought_next_4w_pct"] / vmax
        body += (f'<text x="{l - 8}" y="{y + 17}" font-size="11" text-anchor="end" fill="{INK}">{s["id"]}. '
                 f'{s["name"]}</text><rect x="{l}" y="{y + 5}" width="{bw:.1f}" height="{row - 10}" fill="{INK}"/>'
                 f'<text x="{l + bw + 6:.1f}" y="{y + 18}" font-size="11" fill="{GREY}">{s["bought_next_4w_pct"]:.1f}%</text>')
    xo = l + (w - l - r) * overall_rate * 100 / vmax
    body += (f'<line x1="{xo:.1f}" x2="{xo:.1f}" y1="{t}" y2="{h - 24}" stroke="{GREY}" stroke-dasharray="4 3"/>'
             f'<text x="{xo:.1f}" y="{h - 10}" font-size="10" text-anchor="middle" fill="{GREY}">all customers '
             f'{overall_rate:.1%}</text>')
    return svg("03_bought_next_4_weeks.svg", w, h, "Share who bought again in the 4 held-out weeks, by segment", body)


# ------------------------------------------------------------------------------ main
def main() -> None:
    d = load()
    X, mu, sd = feature_matrix(d)
    n = len(X)
    print(f"{n:,} customers with purchases before the cutoff; features: {', '.join(FEATURES)}")
    rng = np.random.default_rng(SEED)
    sil_idx = rng.choice(n, SIL_SAMPLE, replace=False)
    ari_idx = rng.choice(n, 200_000, replace=False)

    k, table, runs = select_k(X, K_RANGE, sil_idx, ari_idx, verbose=True)
    C, lab, _ = runs[k]
    print(f"Chosen k = {k}")

    # ---- feature sets that were tried (same k rule, same checks)
    y = d["bought_next_4w"]
    feature_sets = []
    for name, cols in FEATURE_SETS.items():
        if name == SERVED_SET:
            kk, tt, lab_ = k, table, lab
        else:
            Xa, _, _ = feature_matrix(d, cols)
            kk, tt, rr = select_k(Xa, range(3, 7), sil_idx, ari_idx)
            lab_ = rr[kk][1]
        r = next(t for t in tt if t["k"] == kk)
        feature_sets.append({"features": name, "k": kk, "silhouette": r["silhouette"],
                             "stability_ari": r["stability_ari"], "eta_squared": round(eta_squared(y, lab_), 4),
                             "served": name == SERVED_SET})
        print(f"  feature set {name:32s} k={kk} silhouette {r['silhouette']:.3f} "
              f"stability {r['stability_ari']:.3f} eta {feature_sets[-1]['eta_squared']:.3f}")

    # ---- profile each segment
    overall = {"visits_median": float(np.median(d["visits"])), "visits_q75": float(np.percentile(d["visits"], 75))}
    total_spend, total_future = d["spend"].sum(), d["spend_next_4w"].sum()
    segs = []
    for j in range(k):
        m = lab == j
        p = {
            "customers": int(m.sum()),
            "pct_customers": round(100 * m.mean(), 1),
            "pct_revenue": round(100 * d["spend"][m].sum() / total_spend, 1),
            "median_recency_days": float(np.median(d["recency_days"][m])),
            "median_visits": float(np.median(d["visits"][m])),
            "median_spend": round(float(np.median(d["spend"][m])), 4),
            "median_age": float(np.median(d["age"][m])),
            "median_online_share": round(float(np.median(d["online_share"][m])), 3),
            "bought_next_4w_pct": round(100 * float(y[m].mean()), 1),
            "pct_revenue_next_4w": round(100 * d["spend_next_4w"][m].sum() / total_future, 1),
            "centroid_z": [round(float(v), 3) for v in C[j]],
        }
        p["name"], p["channel"], p["action"] = describe_segment(p, overall)
        segs.append(p)
    order = np.argsort([-s["pct_revenue"] for s in segs])
    remap = np.empty(k, int)
    remap[order] = np.arange(k)
    lab = remap[lab]
    segs = [segs[i] for i in order]
    C = C[order]
    for i, s in enumerate(segs):
        s["id"] = i + 1

    # ---- usefulness: K-Means vs classic RFM scoring on the held-out weeks
    km_eta = eta_squared(y, lab)
    rfm_groups = rfm_score_groups(d, k)
    rfm_eta = eta_squared(y, rfm_groups)
    rfm_rates = [round(100 * float(y[rfm_groups == g].mean()), 1) for g in range(k)]
    print(f"Held-out weeks, variance of 'bought again' explained: K-Means {km_eta:.3f} vs RFM scores {rfm_eta:.3f}")

    # ---- charts
    sample = rng.choice(n, 4000, replace=False)
    Xs = X[sample] - X.mean(0)
    _, _, Vt = np.linalg.svd(X[rng.choice(n, 100_000, replace=False)] - X.mean(0), full_matrices=False)
    P = Xs @ Vt[:2].T
    ch_k = chart_k(table, k)
    ch_s = chart_scatter(P, lab[sample], [s["name"] for s in segs])
    ch_f = chart_future(segs, float(y.mean()))

    out = {
        "model": "K-Means (k-means++ seeding, Lloyd iterations), NumPy from scratch",
        "task": "customer segmentation (RFM + age + channel)",
        "dataset": "H&M Personalized Fashion Recommendations (Kaggle), cleaned by ml/data_cleaning",
        "cutoff": "2020-08-24",
        "held_out_weeks": ["2020-08-24", "2020-09-22"],
        "customers": n,
        "features": FEATURES,
        "scaler": {"mean": mu.round(5).tolist(), "std": sd.round(5).tolist(),
                   "transform": "recency, frequency, spend*100 as log(1 + x); then (x - mean) / std"},
        "described_by": ["age", "online share"],
        "feature_sets_tried": feature_sets,
        "centroids_z": C.round(4).tolist(),
        "k": k,
        "k_selection": table,
        "k_rule": "highest silhouette among k = 3..8 with stability ARI >= 0.9",
        "segments": segs,
        "validation": {
            "bought_next_4w_overall_pct": round(100 * float(y.mean()), 1),
            "eta_squared_kmeans": round(km_eta, 4),
            "eta_squared_rfm_scores": round(rfm_eta, 4),
            "rfm_score_group_rates_pct": rfm_rates,
            "note": "eta squared = share of the variance in 'bought in the 4 held-out weeks' explained by the "
                    "grouping; the held-out weeks were never used to build the segments.",
        },
        "trained_at": date.today().isoformat(),
    }
    ART.parent.mkdir(parents=True, exist_ok=True)
    ART.write_text(json.dumps(out, indent=1), encoding="utf-8")
    write_report(out, ch_k, ch_s, ch_f)
    print(f"Saved {ART} and {REPORT}")


def write_report(o, ch_k, ch_s, ch_f) -> None:
    v = o["validation"]
    md = [
        "# Customer segments (H&M): RFM K-Means",
        "",
        f"Generated {o['trained_at']} by `ml/models/customer_rfm_segments/train.py` from "
        "`ml/datasets/cleaned/hm/hm_customer_features.csv` (built by `ml/data_cleaning/hm/step4_customer_features.py`).",
        "",
        f"- {o['customers']:,} customers who bought before {o['cutoff']}. Features use only purchases before that date.",
        f"- The weeks {o['held_out_weeks'][0]} to {o['held_out_weeks'][1]} were held out to check the segments "
        "afterwards.",
        "- Clustering features: " + ", ".join(o["features"]) + ". " + o["scaler"]["transform"] + ". "
        "Age and online share are used to describe the segments, not to form them (see section 4).",
        "- Why the log and the scaling: the EDA showed recency, frequency and spend are very skewed (top 10% of "
        "customers bring 51% of spend). Without the log a few heavy buyers would form their own clusters; "
        "without scaling, the feature with the widest range would dominate distances.",
        "",
        "## 1. Choosing the number of segments",
        "",
        f"![choosing k]({ch_k})",
        "",
        "| k | Silhouette (higher better) | Davies-Bouldin (lower better) | Stability ARI | Inertia |",
        "|---|---|---|---|---|",
    ]
    for r in o["k_selection"]:
        mark = " **chosen**" if r["k"] == o["k"] else ""
        md.append(f"| {r['k']}{mark} | {r['silhouette']:.3f} | {r['davies_bouldin']:.3f} | {r['stability_ari']:.3f} | "
                  f"{r['inertia']:,.0f} |")
    md += [
        "",
        f"Rule: {o['k_rule']}. Stability is the adjusted Rand index between K-Means runs started from "
        "different random seeds: near 1 means the same segments come back every time.",
        "",
        "## 2. The segments",
        "",
        f"![segments]({ch_s})",
        "",
        "| # | Segment | Channel | Customers | Revenue share | Median days since last buy | Median shopping days | "
        "Median age | Bought in held-out weeks | Suggested action |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in o["segments"]:
        md.append(f"| {s['id']} | {s['name']} | {s['channel']} | {s['customers']:,} ({s['pct_customers']}%) | "
                  f"{s['pct_revenue']}% | {s['median_recency_days']:.0f} | {s['median_visits']:.0f} | "
                  f"{s['median_age']:.0f} | {s['bought_next_4w_pct']}% | {s['action']} |")
    md += [
        "",
        "Names and actions are generated from each segment's medians by fixed rules in `describe_segment()`, "
        "so they follow the data if the model is retrained.",
        "",
        "## 3. Are the segments useful? Checked on weeks the model never saw",
        "",
        f"![held-out behaviour]({ch_f})",
        "",
        f"- Overall, {v['bought_next_4w_overall_pct']}% of these customers bought again in the held-out weeks; "
        f"by segment it ranges from {min(s['bought_next_4w_pct'] for s in o['segments'])}% to "
        f"{max(s['bought_next_4w_pct'] for s in o['segments'])}%.",
        f"- Variance in \"bought again\" explained by the segments (eta squared): **K-Means {v['eta_squared_kmeans']:.3f}** "
        f"vs **classic RFM scores {v['eta_squared_rfm_scores']:.3f}** (quintile R+F+M score cut into the same "
        f"{o['k']} groups; group rates {', '.join(str(x) + '%' for x in v['rfm_score_group_rates_pct'])}).",
        "",
        "## 4. Feature sets tried",
        "",
        "| Clustering features | k chosen by the rule | Silhouette | Stability ARI | Eta squared on held-out weeks |",
        "|---|---|---|---|---|",
        *[f"| {f['features']}{' **(served)**' if f['served'] else ''} | {f['k']} | {f['silhouette']:.3f} | "
          f"{f['stability_ari']:.3f} | {f['eta_squared']:.3f} |" for f in o["feature_sets_tried"]],
        "",
        "Adding age or online share made the segments less separated and less predictive of what customers "
        "did next. Online share is mostly exactly 0 or 1 for customers who shopped once, so it splits them by "
        "channel rather than by value. Both are kept as descriptions of each segment instead.",
        "",
        "## 5. Limits",
        "",
        "- Segmentation is descriptive, not a predictor: a dedicated churn model (next step of the plan) is "
        "what should rank individual customers. This check shows the segments separate customers who behave "
        "differently afterwards, so the actions per segment are grounded.",
        "",
    ]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    main()
