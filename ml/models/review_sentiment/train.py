"""Feedback sentiment — from-scratch Multinomial Naive Bayes (numpy + stdlib only).

Trains on RentTheRunway review text (the `review_text` + `rating` fields we exclude
from the fit classifier to prevent leakage, but which are perfect for sentiment).
Labels: rating >= 8 -> positive, == 6 -> neutral, <= 4 -> negative.

Candidates compared on the same split:
  - features "words":   single words with common words removed (the first version; it also
                        removed "not" and "too", so "not good" and "too good" looked like "good")
  - features "phrases": text_features.py: negation marking ("don't like" -> not_like), two-word
                        phrases and single words, keeping "not", "too" and "very"
  - scoring "sum":      classic Naive Bayes, the evidence of every word added up
  - training data:      the training reviews only, or also their one-line titles
  - scoring "average":  the evidence averaged per word, so a one-line review and a long review
                        are judged on the same scale (with "sum", long reviews build up large
                        scores and the class bias tuned for them overwhelms a short review)
Split 70 / 15 / 15 (stratified by review). Store reviews are short, so validation and test
each have two parts: the full review texts and the reviews' one-line titles
(`review_summary`, e.g. "Too small", same rating label). On validation: smoothing (alpha)
and a bias per class (reviews are 92% positive, so the bias is learned for macro F1). The
candidate with the best mean validation macro F1 over the two parts is saved; the test
split is scored once at the end. The model only learns from the training reviews' texts.

Also extracts the "top issues" customers raise, by bucketing the words that are
most over-represented in negative reviews into themes (sizing, quality, fit, ...).

Run:
  backend/.venv/Scripts/python.exe ml/models/review_sentiment/train.py
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from common.fit_data import load_raw
from common.np_ml import stratified_split
from text_features import features as phrase_features

ARTIFACTS = ROOT / "ml" / "models" / "review_sentiment" / "artifacts"
CLASSES = ["negative", "neutral", "positive"]
SEED = 42
VOCAB = {"words": 4000, "phrases": 30000}
MIN_DOCS = 3
ALPHAS = (0.5, 1.0)
SCORINGS = ("sum", "average")
TRAIN_ON = ("reviews", "reviews + titles")
BIAS_GRID = {"sum": np.round(np.arange(-8.0, 2.01, 0.25), 2), "average": np.round(np.arange(-1.0, 0.41, 0.02), 2)}
# Sanity check printed after training (not used to choose anything).
PROBES = ["this is too good product", "this is bad product i don't like it", "not good at all",
          "Ran far too small and the zipper broke after a week. Poor quality.", "love it", "it is okay"]

# The first version's word list (used by the "words" feature set and the issue themes).
STOPWORDS = set(
    "a an the and or but if then this that these those i you he she it we they me my your his her its our their "
    "is are was were be been being am do does did have has had will would can could should may might must of to in on "
    "for with at by from as into about over after before out up down off not no so than too very just also really "
    "them there here when where which who what how all any some more most other such only own same each few".split()
)

# Issue themes: a negative review that contains any keyword counts toward the theme.
ISSUE_THEMES = {
    "Sizing": ["small", "big", "tight", "loose", "large", "snug", "size", "sizing", "narrow", "wide"],
    "Length": ["short", "long", "length", "cropped", "petite"],
    "Quality / material": ["cheap", "quality", "material", "fabric", "thin", "flimsy", "poorly", "fell"],
    "Fit / shape": ["fit", "shape", "baggy", "boxy", "unflattering", "weird"],
    "Comfort": ["uncomfortable", "itchy", "scratchy", "stiff", "hot"],
    "Damage / defect": ["ripped", "torn", "stain", "broken", "zipper", "hole", "damaged", "defective"],
}

_TOK = re.compile(r"[a-z']+")


def word_features(text: str) -> list[str]:
    return [t for t in _TOK.findall(text.lower()) if len(t) > 2 and t not in STOPWORDS]


FEATURE_SETS = {"words": word_features, "phrases": phrase_features}


def label_for(rating) -> str | None:
    try:
        r = float(rating)
    except (TypeError, ValueError):
        return None
    if r >= 8:
        return "positive"
    if r <= 4:
        return "negative"
    if r == 6:
        return "neutral"
    return None


def confusion(t, p, k=3):
    cm = np.zeros((k, k), dtype=int)
    np.add.at(cm, (t, p), 1)
    return cm


def f1_per_class(cm) -> list[float]:
    out = []
    for c in range(len(cm)):
        tp = cm[c, c]
        prec = tp / cm[:, c].sum() if cm[:, c].sum() else 0.0
        rec = tp / cm[c].sum() if cm[c].sum() else 0.0
        out.append(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
    return out


def macro_f1(t, p) -> float:
    return float(np.mean(f1_per_class(confusion(t, p))))


def fit_nb(sources, y, vocab_size, alpha):
    """sources: list of (documents, training indices); every listed document is a training example."""
    df = Counter()
    for docs, idx in sources:
        for i in idx:
            df.update(set(docs[i]))
    vocab = [w for w, c in df.most_common(vocab_size) if c >= MIN_DOCS]
    vindex = {w: j for j, w in enumerate(vocab)}
    wc = np.zeros((len(CLASSES), len(vocab)))
    for docs, idx in sources:
        for i in idx:
            js = [vindex[w] for w in docs[i] if w in vindex]
            np.add.at(wc[y[i]], js, 1)
    log_like = np.log((wc + alpha) / (wc.sum(axis=1, keepdims=True) + alpha * len(vocab)))
    return vocab, vindex, log_like


def word_scores(docs, idx, vindex, log_like, scoring) -> np.ndarray:
    """Per-class score of each document; "average" divides by the number of known features."""
    out = np.zeros((len(idx), len(CLASSES)))
    for r, i in enumerate(idx):
        js = [vindex[w] for w in docs[i] if w in vindex]
        if js:
            out[r] = log_like[:, js].sum(axis=1) / (len(js) if scoring == "average" else 1)
    return out


def tune_bias(parts, scoring):
    """Bias per class (positive fixed at 0) that maximises the mean validation macro F1 over the
    parts (full reviews, one-line titles). Returns (mean F1, bias, F1 per part)."""
    best = (-1.0, (0.0, 0.0, 0.0), [])
    grid = BIAS_GRID[scoring]
    for b0 in grid:
        for b1 in grid:
            fs = [macro_f1(yp, (sp + [b0, b1, 0.0]).argmax(axis=1)) for sp, yp in parts]
            f = float(np.mean(fs))
            if f > best[0]:
                best = (f, (float(b0), float(b1), 0.0), fs)
    return best


def main():
    print("Loading RentTheRunway reviews...")
    raw = load_raw()
    texts, titles, labels = [], [], []
    for r in raw:
        lab = label_for(r.get("rating"))
        txt = (r.get("review_text") or "").strip()
        if lab and txt:
            texts.append(txt)
            titles.append((r.get("review_summary") or "").strip())
            labels.append(lab)
    n = len(texts)
    cidx = {c: i for i, c in enumerate(CLASSES)}
    y = np.array([cidx[l] for l in labels])
    print(f"{n:,} labelled reviews")
    tr, va, te = stratified_split(y, (0.7, 0.15, 0.15), seed=SEED)
    tr_t = np.array([i for i in tr if titles[i]])
    va_t = np.array([i for i in va if titles[i]])
    te_t = np.array([i for i in te if titles[i]])

    # ---- Choose features, scoring, smoothing and class bias on VALIDATION ----
    candidates = {}
    for fname, fn in FEATURE_SETS.items():
        docs = [fn(t) for t in texts]
        tdocs = [fn(t) for t in titles]
        for train_on in TRAIN_ON:
            sources = [(docs, tr)] + ([(tdocs, tr_t)] if train_on == "reviews + titles" else [])
            for alpha in ALPHAS:
                vocab, vindex, log_like = fit_nb(sources, y, VOCAB[fname], alpha)
                for scoring in SCORINGS:
                    parts = [(word_scores(docs, va, vindex, log_like, scoring), y[va]),
                             (word_scores(tdocs, va_t, vindex, log_like, scoring), y[va_t])]
                    f, bias, fs = tune_bias(parts, scoring)
                    key = (fname, scoring, train_on)
                    if key not in candidates or f > candidates[key]["val_macro_f1"]:
                        candidates[key] = {"val_macro_f1": f, "val_parts": fs, "alpha": alpha, "bias": bias,
                                           "vocab": vocab, "vindex": vindex, "log_like": log_like,
                                           "docs": docs, "tdocs": tdocs, "fn": fn}
            for scoring in SCORINGS:
                c = candidates[(fname, scoring, train_on)]
                print(f"  {fname:8s} {scoring:8s} {train_on:17s} alpha {c['alpha']} bias {c['bias'][:2]} -> validation "
                      f"macro F1 {c['val_macro_f1']:.4f} (reviews {c['val_parts'][0]:.4f}, titles {c['val_parts'][1]:.4f})")

    chosen = max(candidates, key=lambda k: candidates[k]["val_macro_f1"])
    print(f"Chosen on validation: {chosen}")

    # ---- Score the test split once ----
    def name(key):
        fname, scoring, train_on = key
        if key == ("words", "sum", "reviews"):
            return "Naive Bayes · single words (previous)"
        base = "single words" if fname == "words" else "words + phrases + negation"
        return (f"Naive Bayes · {base}" + (", averaged" if scoring == "average" else "")
                + (", also trained on titles" if train_on == "reviews + titles" else ""))
    comparison = {}
    pos = cidx["positive"]
    comparison["Always 'positive' (baseline)"] = {
        "val_macro_f1": None,
        "test_macro_f1_reviews": round(macro_f1(y[te], np.full(len(te), pos)), 4),
        "test_macro_f1_titles": round(macro_f1(y[te_t], np.full(len(te_t), pos)), 4),
        "test_accuracy_reviews": round(float((y[te] == pos).mean()), 4),
    }
    test_cm = test_cm_titles = None
    for key, c in candidates.items():
        p = (word_scores(c["docs"], te, c["vindex"], c["log_like"], key[1]) + c["bias"]).argmax(axis=1)
        pt = (word_scores(c["tdocs"], te_t, c["vindex"], c["log_like"], key[1]) + c["bias"]).argmax(axis=1)
        comparison[name(key)] = {"val_macro_f1": round(c["val_macro_f1"], 4),
                                  "test_macro_f1_reviews": round(macro_f1(y[te], p), 4),
                                  "test_macro_f1_titles": round(macro_f1(y[te_t], pt), 4),
                                  "test_accuracy_reviews": round(float((p == y[te]).mean()), 4)}
        if key == chosen:
            test_cm, test_cm_titles = confusion(y[te], p), confusion(y[te_t], pt)
    for k, v in comparison.items():
        print(f"  {k:72s} test macro F1 reviews {v['test_macro_f1_reviews']:.4f} · titles {v['test_macro_f1_titles']:.4f}")
    m = candidates[chosen]
    per_class = [float(f) for f in f1_per_class(test_cm)]
    acc = float(np.trace(test_cm) / test_cm.sum())
    mf1 = float(np.mean(per_class))
    mf1_titles = float(np.mean(f1_per_class(test_cm_titles)))

    # Sentiment distribution over ALL labelled reviews.
    dist = Counter(labels)
    dist_pct = {c: round(dist[c] / n * 100, 1) for c in CLASSES}

    # Top issues: themes present in NEGATIVE reviews.
    neg_toks = [set(word_features(texts[i])) for i in range(n) if labels[i] == "negative"]
    n_neg = len(neg_toks)
    top_issues = []
    for theme, kws in ISSUE_THEMES.items():
        c = sum(1 for toks in neg_toks if set(kws) & toks)
        top_issues.append({"theme": theme, "reviews": c, "pct_of_negative": round(c / n_neg * 100, 1) if n_neg else 0.0})
    top_issues.sort(key=lambda t: t["reviews"], reverse=True)

    # Most distinctive negative single words (highest neg-vs-positive log-likelihood ratio).
    ll = m["log_like"]
    ratio = ll[cidx["negative"]] - ll[cidx["positive"]]
    top_neg_words = [m["vocab"][j] for j in np.argsort(ratio)[::-1] if "__" not in m["vocab"][j]][:15]

    blob = {
        "model": "multinomial_naive_bayes",
        "features": chosen[0],
        "scoring": chosen[1],
        "trained_on": chosen[2],
        "feature_code": "ml/models/review_sentiment/text_features.py" if chosen[0] == "phrases" else "train.py word_features",
        "task": "review sentiment (negative / neutral / positive)",
        "dataset": "RentTheRunway reviews (UCSD McAuley / Misra et al. 2018)",
        "reviews": n,
        "split": {"train": len(tr), "validation": len(va), "test": len(te), "train_titles": len(tr_t),
                  "validation_titles": len(va_t), "test_titles": len(te_t)},
        "classes": CLASSES,
        "alpha": m["alpha"],
        "class_bias": [round(b, 4) for b in m["bias"]],
        "metrics": {"accuracy": round(acc, 4), "macro_f1": round(mf1, 4),
                    "macro_f1_titles": round(mf1_titles, 4),
                    "f1_per_class": {c: round(f, 4) for c, f in zip(CLASSES, per_class)}},
        "comparison": comparison,
        "confusion_matrix": test_cm.tolist(),
        "confusion_matrix_titles": test_cm_titles.tolist(),
        "sentiment_distribution": dist_pct,
        "sentiment_counts": {c: int(dist[c]) for c in CLASSES},
        "top_issues": top_issues,
        "top_negative_words": top_neg_words,
        "negative_reviews": n_neg,
        "note": "Resolution status (solved / unsolved) is NOT in the dataset — needs a support-ticket source.",
        "trained_at": date.today().isoformat(),
        # Compact model for serving: score(class) = sum (or, with scoring "average", the mean) of
        # log_like over the text's known features + class_bias.
        "vocab": m["vocab"],
        "log_like": np.round(ll, 4).tolist(),
    }
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS / "sentiment_nb.json").write_text(json.dumps(blob), encoding="utf-8")
    print(f"\nTest: reviews macro F1 {mf1:.3f} (accuracy {acc:.3f}, per class {[round(f, 3) for f in per_class]}) · "
          f"titles macro F1 {mf1_titles:.3f}")
    print("Sanity check (not used for choosing):")
    probe = (word_scores([m["fn"](t) for t in PROBES], range(len(PROBES)), m["vindex"], ll, chosen[1]) + m["bias"])
    for t, k in zip(PROBES, probe.argmax(axis=1)):
        print(f"  {CLASSES[k]:8s} | {t}")
    print(f"Saved: {ARTIFACTS / 'sentiment_nb.json'}")


if __name__ == "__main__":
    main()
