"""From-scratch ML utilities (numpy + stdlib only).

Contains the leakage-safe preprocessing (median impute + standardize numerics,
top-k one-hot for categoricals) and a multinomial logistic regression trained by
mini-batch gradient descent. Preprocessing params + weights serialize to JSON so
the backend can run inference with numpy alone (no pandas / scikit-learn).
"""

from __future__ import annotations

import numpy as np

LABELS = ["small", "fit", "large"]  # softmax output column order
OTHER = "__other__"


# --------------------------------------------------------------------- #
# Preprocessing                                                          #
# --------------------------------------------------------------------- #
def fit_preprocessor(rows, numeric, categorical, top_k=25):
    """Learn impute/scale stats and categorical vocabularies from TRAIN rows."""
    params = {"numeric": {}, "categorical": {}, "numeric_order": list(numeric), "categorical_order": list(categorical)}

    for feat in numeric:
        vals = np.array([r[feat] for r in rows if r[feat] is not None], dtype=float)
        median = float(np.median(vals)) if vals.size else 0.0
        # Standardize using stats AFTER median-impute, computed on train.
        filled = np.array([(r[feat] if r[feat] is not None else median) for r in rows], dtype=float)
        mean = float(filled.mean()) if filled.size else 0.0
        std = float(filled.std()) or 1.0
        params["numeric"][feat] = {"median": median, "mean": mean, "std": std}

    for feat in categorical:
        counts = {}
        for r in rows:
            v = r[feat] if r[feat] is not None else OTHER
            counts[v] = counts.get(v, 0) + 1
        ranked = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
        vocab = [k for k, _ in ranked if k != OTHER][:top_k]
        vocab.append(OTHER)  # catch-all for unknown / missing
        params["categorical"][feat] = vocab

    # Build the fixed feature column order.
    order = list(numeric)
    for feat in categorical:
        order += [f"{feat}={v}" for v in params["categorical"][feat]]
    params["feature_order"] = order
    params["n_features"] = len(order)
    return params


def transform(rows, params) -> np.ndarray:
    n = len(rows)
    cols = []
    for feat in params["numeric_order"]:
        p = params["numeric"][feat]
        v = np.array([(r[feat] if r[feat] is not None else p["median"]) for r in rows], dtype=float)
        cols.append(((v - p["mean"]) / p["std"]).reshape(n, 1))
    for feat in params["categorical_order"]:
        vocab = params["categorical"][feat]
        index = {v: i for i, v in enumerate(vocab)}
        block = np.zeros((n, len(vocab)), dtype=float)
        for i, r in enumerate(rows):
            v = r[feat] if r[feat] is not None else OTHER
            block[i, index.get(v, index[OTHER])] = 1.0
        cols.append(block)
    return np.hstack(cols) if cols else np.zeros((n, 0))


# --------------------------------------------------------------------- #
# Multinomial logistic regression (softmax) via gradient descent        #
# --------------------------------------------------------------------- #
def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class SoftmaxRegression:
    def __init__(self, n_classes, lr=0.3, l2=1e-4, epochs=60, batch_size=2048, seed=42):
        self.n_classes = n_classes
        self.lr = lr
        self.l2 = l2
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed
        self.W = None
        self.b = None
        self.history = []

    def fit(self, X, y, class_weight="balanced"):
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        k = self.n_classes
        self.W = np.zeros((d, k))
        self.b = np.zeros(k)

        Y = np.zeros((n, k))
        Y[np.arange(n), y] = 1.0

        counts = np.bincount(y, minlength=k).astype(float)
        if class_weight == "balanced":
            cw = n / (k * np.where(counts == 0, 1, counts))
        elif class_weight == "sqrt":
            # Dampened balancing: keeps minority sensitivity without collapsing accuracy.
            cw = np.sqrt(n / (k * np.where(counts == 0, 1, counts)))
        else:
            cw = np.ones(k)
        sw = cw[y]  # per-sample weight

        for epoch in range(self.epochs):
            perm = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                bi = perm[start : start + self.batch_size]
                Xb, Yb, swb = X[bi], Y[bi], sw[bi]
                P = _softmax(Xb @ self.W + self.b)
                G = (P - Yb) * swb[:, None]
                m = len(bi)
                gradW = Xb.T @ G / m + self.l2 * self.W
                gradb = G.sum(axis=0) / m
                self.W -= self.lr * gradW
                self.b -= self.lr * gradb
            # Weighted training loss for the convergence history.
            P = _softmax(X @ self.W + self.b)
            ll = -(sw * np.log((P * Y).sum(axis=1) + 1e-12)).sum() / sw.sum()
            self.history.append(round(float(ll), 4))
        return self

    def predict_proba(self, X):
        return _softmax(X @ self.W + self.b)

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)


# --------------------------------------------------------------------- #
# Splitting + metrics (numpy only)                                      #
# --------------------------------------------------------------------- #
def stratified_split(y, fracs=(0.7, 0.15, 0.15), seed=42):
    rng = np.random.default_rng(seed)
    train, val, test = [], [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n = len(idx)
        n_tr = int(round(fracs[0] * n))
        n_va = int(round(fracs[1] * n))
        train += idx[:n_tr].tolist()
        val += idx[n_tr : n_tr + n_va].tolist()
        test += idx[n_tr + n_va :].tolist()
    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return np.array(train), np.array(val), np.array(test)


def tune_decision_weights(y_va, proba_va, k=None, grid=None):
    """Grid-search per-class decision multipliers on VALIDATION to maximise macro-F1.

    The decision becomes argmax(proba * w). The reference class 'fit' (index 1) is
    fixed at 1.0; the minority classes 'small'/'large' are swept. Selected on the
    validation split ONLY, then applied unchanged to test — so the macro-F1 lift is
    a real generalisation gain, not test-set fitting. Returns a length-k array."""
    k = k or proba_va.shape[1]
    if grid is None:
        grid = np.arange(0.4, 3.01, 0.1)
    best_f, best_w = -1.0, np.ones(k)
    for ws in grid:
        for wl in grid:
            w = np.array([ws, 1.0, wl])
            pred = (proba_va * w).argmax(axis=1)
            f = class_report(confusion(y_va, pred, k))["macro_f1"]
            if f > best_f:
                best_f, best_w = f, w
    return best_w


def confusion(y_true, y_pred, k):
    cm = np.zeros((k, k), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def class_report(cm):
    """Return per-class precision/recall/f1 and macro/weighted/accuracy from a cm."""
    k = cm.shape[0]
    support = cm.sum(axis=1)
    out = {}
    precisions, recalls, f1s = [], [], []
    for i in range(k):
        tp = cm[i, i]
        pred_pos = cm[:, i].sum()
        prec = tp / pred_pos if pred_pos else 0.0
        rec = tp / support[i] if support[i] else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        out[i] = {"precision": prec, "recall": rec, "f1": f1, "support": int(support[i])}
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
    total = cm.sum()
    acc = np.trace(cm) / total if total else 0.0
    w = support / total if total else np.zeros(k)
    out["accuracy"] = float(acc)
    out["balanced_accuracy"] = float(np.mean(recalls))  # macro-recall
    out["macro_f1"] = float(np.mean(f1s))
    out["weighted_f1"] = float(np.sum(np.array(f1s) * w))
    return out


def cross_entropy(y_true, proba):
    n = len(y_true)
    return float(-np.log(proba[np.arange(n), y_true] + 1e-12).mean())


# --------------------------------------------------------------------- #
# Regression: ordinary / ridge least squares + metrics                   #
# --------------------------------------------------------------------- #
class LinearRegression:
    """Closed-form least squares with optional L2 (ridge). The bias term is
    never regularised. Exact solution via np.linalg.solve — no iteration."""

    def __init__(self, l2: float = 0.0):
        self.l2 = l2
        self.coef_ = None  # includes bias as coef_[0]

    @staticmethod
    def _augment(X):
        return np.hstack([np.ones((len(X), 1)), X])

    def fit(self, X, y):
        Xb = self._augment(X)
        d = Xb.shape[1]
        reg = self.l2 * np.eye(d)
        reg[0, 0] = 0.0  # don't penalise the intercept
        self.coef_ = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ y)
        return self

    def predict(self, X):
        return self._augment(X) @ self.coef_


def mae(y, p):
    return float(np.abs(np.asarray(y) - np.asarray(p)).mean())


def rmse(y, p):
    return float(np.sqrt(((np.asarray(y) - np.asarray(p)) ** 2).mean()))


def r2(y, p):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    ss_res = ((y - p) ** 2).sum()
    ss_tot = ((y - y.mean()) ** 2).sum()
    return float(1 - ss_res / ss_tot) if ss_tot else 0.0


# --------------------------------------------------------------------- #
# Decision tree (CART, histogram splits, weighted Gini) — from scratch   #
# --------------------------------------------------------------------- #
class DecisionTree:
    """Histogram-based CART classifier with weighted Gini impurity.

    Features are binned into quantiles once, then each node finds the best
    (feature, bin-threshold) split by a vectorised scan over bins. Supports
    sample weights so we can use the same sqrt-balanced weighting as the LR.
    """

    def __init__(self, max_depth=12, min_leaf=250, n_bins=32, n_classes=3, seed=42, max_features=None):
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.n_bins = n_bins
        self.k = n_classes
        self.seed = seed
        self.max_features = max_features  # None = consider all features at each split
        self.edges_ = None
        self.tree_ = None
        self.n_nodes_ = 0
        self.max_reached_ = 0
        self._feat_rng = np.random.default_rng(seed)

    def _bin(self, X):
        cols = [np.searchsorted(self.edges_[j], X[:, j]).astype(np.int16) for j in range(X.shape[1])]
        return np.stack(cols, axis=1)

    def fit(self, X, y, sample_weight=None):
        n, d = X.shape
        sw = np.ones(n) if sample_weight is None else sample_weight
        qs = np.linspace(0, 1, self.n_bins + 1)[1:-1]
        self.edges_ = [np.quantile(X[:, j], qs) for j in range(d)]
        Xb = self._bin(X)
        self.tree_ = self._build(Xb, y, sw, 0)
        return self

    def fit_prebinned(self, Xb, y, sw, edges, feat_rng=None):
        """Build the tree from already-binned data + shared edges (for the forest)."""
        self.edges_ = edges
        if feat_rng is not None:
            self._feat_rng = feat_rng
        self.tree_ = self._build(Xb, y, sw, 0)
        return self

    def _leaf(self, y, sw):
        dist = np.bincount(y, weights=sw, minlength=self.k)
        s = dist.sum()
        return {"leaf": True, "dist": (dist / s if s else np.ones(self.k) / self.k)}

    def _best_split(self, Xb, y, sw):
        n, d = Xb.shape
        total = np.bincount(y, weights=sw, minlength=self.k)
        N = sw.sum()
        parent = 1.0 - ((total / N) ** 2).sum()
        best_gain, best = 1e-7, None
        if self.max_features and self.max_features < d:
            feats = self._feat_rng.choice(d, self.max_features, replace=False)
        else:
            feats = range(d)
        for j in feats:
            hist = np.zeros((self.n_bins, self.k))
            np.add.at(hist, (Xb[:, j], y), sw)
            cum = np.cumsum(hist, axis=0)            # left class counts per threshold
            left_tot = cum.sum(axis=1)
            right_tot = N - left_tot
            valid = (left_tot >= self.min_leaf) & (right_tot >= self.min_leaf)
            if not valid.any():
                continue
            lt = np.where(left_tot == 0, 1, left_tot)[:, None]
            rt = np.where(right_tot == 0, 1, right_tot)[:, None]
            left_gini = 1.0 - ((cum / lt) ** 2).sum(axis=1)
            right_gini = 1.0 - (((total - cum) / rt) ** 2).sum(axis=1)
            gain = parent - (left_tot / N * left_gini + right_tot / N * right_gini)
            gain = np.where(valid, gain, -1.0)
            t = int(gain.argmax())
            if gain[t] > best_gain:
                best_gain, best = gain[t], (j, t)
        return best

    def _build(self, Xb, y, sw, depth):
        self.n_nodes_ += 1
        self.max_reached_ = max(self.max_reached_, depth)
        if depth >= self.max_depth or len(y) < 2 * self.min_leaf or (y == y[0]).all():
            return self._leaf(y, sw)
        split = self._best_split(Xb, y, sw)
        if split is None:
            return self._leaf(y, sw)
        j, t = split
        mask = Xb[:, j] <= t
        if mask.sum() < self.min_leaf or (~mask).sum() < self.min_leaf:
            return self._leaf(y, sw)
        return {
            "leaf": False,
            "feat": j,
            "thr": t,
            "left": self._build(Xb[mask], y[mask], sw[mask], depth + 1),
            "right": self._build(Xb[~mask], y[~mask], sw[~mask], depth + 1),
        }

    def predict_proba_binned(self, Xb):
        """Send all rows down the tree together: each split divides the row indices in one
        NumPy step, so a million customers take seconds instead of a Python loop per row."""
        out = np.zeros((len(Xb), self.k))
        stack = [(self.tree_, np.arange(len(Xb)))]
        while stack:
            node, idx = stack.pop()
            if idx.size == 0:
                continue
            if node["leaf"]:
                out[idx] = node["dist"]
                continue
            go_left = Xb[idx, node["feat"]] <= node["thr"]
            stack.append((node["left"], idx[go_left]))
            stack.append((node["right"], idx[~go_left]))
        return out

    def predict_proba(self, X):
        return self.predict_proba_binned(self._bin(X))

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

    @staticmethod
    def _struct_to_dict(node):
        if node["leaf"]:
            return {"leaf": True, "dist": [round(float(x), 5) for x in node["dist"]]}
        return {"leaf": False, "feat": int(node["feat"]), "thr": int(node["thr"]),
                "left": DecisionTree._struct_to_dict(node["left"]),
                "right": DecisionTree._struct_to_dict(node["right"])}

    def struct_dict(self):
        """The tree structure only (no edges) — for ensemble serialization."""
        return self._struct_to_dict(self.tree_)

    # --- serialization (JSON-friendly) ---
    def to_dict(self):
        conv = DecisionTree._struct_to_dict
        return {
            "edges": [[float(e) for e in self.edges_[j]] for j in range(len(self.edges_))],
            "tree": conv(self.tree_),
            "n_bins": self.n_bins,
            "max_depth": self.max_depth,
            "min_leaf": self.min_leaf,
            "n_nodes": self.n_nodes_,
            "depth_reached": self.max_reached_,
        }


def bin_matrix(X, edges):
    """Bin each column of X with its quantile edges -> integer bin indices."""
    cols = [np.searchsorted(edges[j], X[:, j]).astype(np.int16) for j in range(X.shape[1])]
    return np.stack(cols, axis=1)


# --------------------------------------------------------------------- #
# Random Forest — bootstrap + per-split feature subsampling (from scratch) #
# --------------------------------------------------------------------- #
class RandomForest:
    """Bagged ensemble of DecisionTrees with shared global bins.

    Bins are computed once on the training matrix (like LightGBM's global bins),
    then each tree is grown on a bootstrap resample while considering a random
    subset of features at every split — the two sources of de-correlation that
    let averaging cut variance.
    """

    def __init__(self, n_estimators=25, max_depth=14, min_leaf=120, n_bins=32,
                 max_features=8, n_classes=3, seed=42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.n_bins = n_bins
        self.max_features = max_features
        self.k = n_classes
        self.seed = seed
        self.edges_ = None
        self.trees_ = []

    def fit(self, X, y, sample_weight=None, progress=None):
        n, d = X.shape
        sw = np.ones(n) if sample_weight is None else sample_weight
        qs = np.linspace(0, 1, self.n_bins + 1)[1:-1]
        self.edges_ = [np.quantile(X[:, j], qs) for j in range(d)]
        Xb = bin_matrix(X, self.edges_)
        rng = np.random.default_rng(self.seed)

        self.trees_ = []
        for t in range(self.n_estimators):
            idx = rng.integers(0, n, n)  # bootstrap sample (with replacement)
            tree = DecisionTree(self.max_depth, self.min_leaf, self.n_bins, self.k,
                                seed=self.seed + t, max_features=self.max_features)
            tree.fit_prebinned(Xb[idx], y[idx], sw[idx], self.edges_,
                               feat_rng=np.random.default_rng(self.seed + 1000 + t))
            self.trees_.append(tree)
            if progress:
                progress(t + 1, self.n_estimators)
        return self

    def predict_proba(self, X):
        Xb = bin_matrix(X, self.edges_)
        out = np.zeros((len(X), self.k))
        for tree in self.trees_:
            out += tree.predict_proba_binned(Xb)
        return out / len(self.trees_)

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

    def to_dict(self):
        return {
            "edges": [[float(e) for e in self.edges_[j]] for j in range(len(self.edges_))],
            "trees": [tree.struct_dict() for tree in self.trees_],
            "n_bins": self.n_bins,
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "min_leaf": self.min_leaf,
            "max_features": self.max_features,
            "total_nodes": sum(t.n_nodes_ for t in self.trees_),
        }


# --------------------------------------------------------------------- #
# Gradient Boosting (multiclass softmax, Friedman leaves) — from scratch  #
# --------------------------------------------------------------------- #
class GradientBoosting:
    """Multiclass gradient boosting with shallow histogram regression trees.

    Each round fits one regression tree per class to that class's softmax
    residual (y - p), with Friedman leaf values ((K-1)/K · Σg / Σh). The raw
    scores accumulate `learning_rate · tree`, and softmax maps them to
    probabilities. Sample weights fold into the gradient/hessian so we keep the
    same sqrt-balanced weighting as the other models.
    """

    def __init__(self, n_estimators=60, learning_rate=0.25, max_depth=3,
                 min_leaf=300, n_bins=32, n_classes=3, seed=42):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.n_bins = n_bins
        self.k = n_classes
        self.seed = seed
        self.edges_ = None
        self.iters_ = []  # list[round] of list[class] of node-dict

    def _bin(self, X):
        return bin_matrix(X, self.edges_)

    def _build_reg(self, Xb, grad, hess, depth):
        n = len(grad)
        G, H = grad.sum(), hess.sum()
        leaf = {"leaf": True, "val": float(((self.k - 1) / self.k) * G / (H + 1e-6))}
        if depth >= self.max_depth or n < 2 * self.min_leaf:
            return leaf
        G2 = float((grad * grad).sum())
        parent_sse = G2 - G * G / n
        best_gain, best = 1e-9, None
        for j in range(Xb.shape[1]):
            col = Xb[:, j]
            cnt = np.bincount(col, minlength=self.n_bins).astype(float)
            sg = np.bincount(col, weights=grad, minlength=self.n_bins)
            sg2 = np.bincount(col, weights=grad * grad, minlength=self.n_bins)
            nL = np.cumsum(cnt)
            sgL = np.cumsum(sg)
            sg2L = np.cumsum(sg2)
            nR = n - nL
            valid = (nL >= self.min_leaf) & (nR >= self.min_leaf)
            if not valid.any():
                continue
            nLs = np.where(nL == 0, 1, nL)
            nRs = np.where(nR == 0, 1, nR)
            sseL = sg2L - sgL * sgL / nLs
            sseR = (G2 - sg2L) - (G - sgL) ** 2 / nRs
            gain = np.where(valid, parent_sse - (sseL + sseR), -1.0)
            t = int(gain.argmax())
            if gain[t] > best_gain:
                best_gain, best = gain[t], (j, t)
        if best is None:
            return leaf
        j, t = best
        mask = Xb[:, j] <= t
        if mask.sum() < self.min_leaf or (~mask).sum() < self.min_leaf:
            return leaf
        return {
            "leaf": False, "feat": j, "thr": t,
            "left": self._build_reg(Xb[mask], grad[mask], hess[mask], depth + 1),
            "right": self._build_reg(Xb[~mask], grad[~mask], hess[~mask], depth + 1),
        }

    @staticmethod
    def _predict_tree(tree, Xb):
        out = np.empty(len(Xb))

        def rec(node, idx):
            if node["leaf"]:
                out[idx] = node["val"]
                return
            col = Xb[idx, node["feat"]]
            m = col <= node["thr"]
            rec(node["left"], idx[m])
            rec(node["right"], idx[~m])

        rec(tree, np.arange(len(Xb)))
        return out

    def fit(self, X, y, sample_weight=None, progress=None):
        n, d = X.shape
        qs = np.linspace(0, 1, self.n_bins + 1)[1:-1]
        self.edges_ = [np.quantile(X[:, j], qs) for j in range(d)]
        Xb = self._bin(X)
        Y = np.zeros((n, self.k))
        Y[np.arange(n), y] = 1.0
        sw = np.ones(n) if sample_weight is None else sample_weight
        F = np.zeros((n, self.k))
        self.iters_ = []
        for m in range(self.n_estimators):
            P = _softmax(F)
            round_trees = []
            for kk in range(self.k):
                grad = (Y[:, kk] - P[:, kk]) * sw
                hess = (P[:, kk] * (1 - P[:, kk])) * sw
                tree = self._build_reg(Xb, grad, hess, 0)
                F[:, kk] += self.learning_rate * self._predict_tree(tree, Xb)
                round_trees.append(tree)
            self.iters_.append(round_trees)
            if progress:
                progress(m + 1, self.n_estimators)
        return self

    def predict_proba(self, X):
        Xb = self._bin(X)
        F = np.zeros((len(X), self.k))
        for round_trees in self.iters_:
            for kk, tree in enumerate(round_trees):
                F[:, kk] += self.learning_rate * self._predict_tree(tree, Xb)
        return _softmax(F)

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

    def to_dict(self):
        def conv(node):
            if node["leaf"]:
                return {"leaf": True, "val": round(float(node["val"]), 6)}
            return {"leaf": False, "feat": int(node["feat"]), "thr": int(node["thr"]),
                    "left": conv(node["left"]), "right": conv(node["right"])}
        return {
            "edges": [[float(e) for e in self.edges_[j]] for j in range(len(self.edges_))],
            "iterations": [[conv(t) for t in rt] for rt in self.iters_],
            "learning_rate": self.learning_rate,
            "n_bins": self.n_bins,
            "n_estimators": self.n_estimators,
            "n_classes": self.k,
        }


# --------------------------------------------------------------------- #
# Linear SVM (one-vs-rest hinge loss, subgradient descent) — from scratch #
# --------------------------------------------------------------------- #
class LinearSVM:
    """Multiclass linear SVM via K one-vs-rest hinge-loss classifiers trained by
    mini-batch subgradient descent with L2 regularisation.

    SVM is a max-margin, not a probabilistic, model — `predict_proba` applies a
    softmax to the decision scores so the UI can show percentages, but these are
    uncalibrated margins (expect a higher cross-entropy than the boosters).
    """

    def __init__(self, n_classes, lr=0.1, l2=1e-4, epochs=60, batch_size=2048, seed=42):
        self.k = n_classes
        self.lr = lr
        self.l2 = l2
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed
        self.W = None
        self.b = None
        self.history = []

    def fit(self, X, y, sample_weight=None):
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        self.W = np.zeros((d, self.k))
        self.b = np.zeros(self.k)
        # One-vs-rest targets: +1 for the true class column, -1 elsewhere.
        T = -np.ones((n, self.k))
        T[np.arange(n), y] = 1.0
        sw = np.ones(n) if sample_weight is None else sample_weight

        for _ in range(self.epochs):
            perm = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                bi = perm[start : start + self.batch_size]
                Xb, Tb, swb = X[bi], T[bi], sw[bi]
                S = Xb @ self.W + self.b          # decision scores
                margin = Tb * S                    # want >= 1
                active = (margin < 1).astype(float)
                dS = (-Tb * active) * swb[:, None]  # hinge subgradient wrt scores
                m = len(bi)
                gradW = Xb.T @ dS / m + self.l2 * self.W
                gradb = dS.sum(axis=0) / m
                self.W -= self.lr * gradW
                self.b -= self.lr * gradb
            # Mean weighted hinge loss for the training curve.
            S = X @ self.W + self.b
            hinge = np.maximum(0, 1 - T * S)
            self.history.append(round(float((sw[:, None] * hinge).sum() / sw.sum()), 4))
        return self

    def decision_function(self, X):
        return X @ self.W + self.b

    def predict_proba(self, X):
        return _softmax(self.decision_function(X))

    def predict(self, X):
        return self.decision_function(X).argmax(axis=1)


# --------------------------------------------------------------------- #
# K-Nearest Neighbours (distance + class weighted vote) — from scratch    #
# --------------------------------------------------------------------- #
class KNN:
    """Weighted k-NN over a stratified prototype subsample.

    Keeping all 125k training rows as references would make prediction slow and
    the saved model huge, so we store a stratified subsample. Each neighbour
    votes with weight 1/distance x sqrt-balanced class weight, so minority
    classes are not drowned out by the majority.
    """

    def __init__(self, k=25, n_prototypes=8000, n_classes=3, seed=42):
        self.k = k
        self.n_prototypes = n_prototypes
        self.n_classes = n_classes
        self.seed = seed
        self.Xp = None
        self.yp = None
        self.class_w = None
        self._pn2 = None

    def fit(self, X, y, sample_weight=None):
        rng = np.random.default_rng(self.seed)
        counts = np.bincount(y, minlength=self.n_classes).astype(float)
        self.class_w = np.sqrt(len(y) / (self.n_classes * np.where(counts == 0, 1, counts)))
        # Stratified prototype subsample (proportional per class).
        keep = []
        for c in range(self.n_classes):
            idx = np.where(y == c)[0]
            take = min(len(idx), int(round(self.n_prototypes * len(idx) / len(y))))
            keep.append(rng.choice(idx, take, replace=False))
        keep = np.concatenate(keep)
        self.Xp = X[keep]
        self.yp = y[keep]
        self._pn2 = (self.Xp ** 2).sum(axis=1)
        return self

    def predict_proba(self, X, batch=1000):
        n = len(X)
        out = np.zeros((n, self.n_classes))
        xn2 = (X ** 2).sum(axis=1)
        for s in range(0, n, batch):
            Xb = X[s : s + batch]
            # squared euclidean distances to every prototype
            d2 = xn2[s : s + batch, None] + self._pn2[None, :] - 2.0 * Xb @ self.Xp.T
            np.maximum(d2, 0, out=d2)
            knn = np.argpartition(d2, self.k, axis=1)[:, : self.k]
            nd = np.take_along_axis(d2, knn, axis=1)
            nl = self.yp[knn]
            w = (1.0 / (np.sqrt(nd) + 1e-6)) * self.class_w[nl]
            block = out[s : s + batch]
            for c in range(self.n_classes):
                block[:, c] = (w * (nl == c)).sum(axis=1)
            totals = block.sum(axis=1, keepdims=True)
            out[s : s + batch] = block / np.where(totals == 0, 1, totals)
        return out

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

    def to_dict(self, decimals=4):
        return {
            "k": self.k,
            "n_classes": self.n_classes,
            "class_w": [round(float(w), 5) for w in self.class_w],
            "prototypes": np.round(self.Xp, decimals).tolist(),
            "labels": [int(v) for v in self.yp],
        }
