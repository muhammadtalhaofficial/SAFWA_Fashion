"""The eight algorithms behind one interface, so every phase treats them the same way.

    model = build(name, **hyperparameters)
    model.fit(X, y, sample_weight)      # class weights from Phase 4, step 24
    model.predict_proba(X)              # n × 3 probabilities (small, fit, large)
    model.loss_history                  # per-epoch / per-iteration training loss, when it has one

All implementations are from scratch in NumPy (ml/common/np_ml.py plus the two
small classes below).
"""

from __future__ import annotations

import numpy as np

from common.np_ml import (
    KNN,
    DecisionTree,
    GradientBoosting,
    LinearRegression,
    LinearSVM,
    RandomForest,
    SoftmaxRegression,
    _softmax,
)

K = 3

# name -> (default hyperparameters, one-line description)
ALGORITHMS = {
    "Linear Regression": ({"l2": 1.0}, "least squares on each class's 0/1 indicator (linear probability model)"),
    "Logistic Regression": ({"lr": 0.3, "l2": 1e-4, "epochs": 60, "batch_size": 2048},
                            "softmax regression trained by mini-batch stochastic gradient descent"),
    "Gradient Descent": ({"lr": 0.5, "l2": 1e-4, "iterations": 300},
                         "softmax regression trained by plain full-batch gradient descent"),
    "SVM": ({"lr": 0.1, "l2": 1e-4, "epochs": 60, "batch_size": 2048},
            "linear support vector machine, one-vs-rest hinge loss"),
    "KNN": ({"k": 25, "n_prototypes": 8000}, "k nearest neighbours over 8,000 class-balanced prototypes"),
    "Decision Tree": ({"max_depth": 12, "min_leaf": 250}, "single CART tree, Gini impurity"),
    "Random Forest": ({"n_estimators": 25, "max_depth": 14, "min_leaf": 120, "max_features": 8},
                      "bagged trees with random feature subsets"),
    "Gradient Boosting": ({"n_estimators": 80, "learning_rate": 0.2, "max_depth": 3, "min_leaf": 300},
                          "trees added one at a time, each correcting the last (XGBoost-style)"),
}


class LinearProbability:
    """One ridge regression per class on the 0/1 indicator; scores clipped and normalised."""

    def __init__(self, l2=1.0):
        self.l2 = l2
        self.coef_ = None  # (d + 1) × 3, first row is the intercept
        self.loss_history = []

    def fit(self, X, y, sample_weight=None):
        """Weighted ridge least squares, closed form: (XᵀWX + λI) β = XᵀWY (intercept not penalised)."""
        w = np.ones(len(y)) if sample_weight is None else sample_weight
        Xb = np.hstack([np.ones((len(X), 1)), X])
        Y = np.zeros((len(y), K))
        Y[np.arange(len(y)), y] = 1
        reg = self.l2 * np.eye(Xb.shape[1])
        reg[0, 0] = 0
        self.coef_ = np.linalg.solve(Xb.T @ (Xb * w[:, None]) + reg, Xb.T @ (Y * w[:, None]))
        self.loss_history = [float((w * ((Xb @ self.coef_ - Y) ** 2).sum(axis=1)).sum() / w.sum())]
        return self

    def scores(self, X):
        return np.hstack([np.ones((len(X), 1)), X]) @ self.coef_

    def predict_proba(self, X):
        s = np.clip(self.scores(X), 1e-3, None)
        return s / s.sum(axis=1, keepdims=True)


class BatchGDSoftmax:
    """Softmax regression with full-batch gradient descent: every step uses all rows."""

    def __init__(self, lr=0.5, l2=1e-4, iterations=300):
        self.lr, self.l2, self.iterations = lr, l2, iterations
        self.W = self.b = None
        self.loss_history = []

    def fit(self, X, y, sample_weight=None):
        n, d = X.shape
        sw = np.ones(n) if sample_weight is None else sample_weight
        Y = np.zeros((n, K))
        Y[np.arange(n), y] = 1
        self.W, self.b = np.zeros((d, K)), np.zeros(K)
        for _ in range(self.iterations):
            P = _softmax(X @ self.W + self.b)
            G = (P - Y) * sw[:, None] / sw.sum()
            self.W -= self.lr * (X.T @ G + self.l2 * self.W)
            self.b -= self.lr * G.sum(axis=0)
            loss = -(sw * np.log((P * Y).sum(axis=1) + 1e-12)).sum() / sw.sum()
            self.loss_history.append(float(loss))
        return self

    def predict_proba(self, X):
        return _softmax(X @ self.W + self.b)


class _Wrap:
    """Gives every np_ml model the same fit(X, y, sample_weight) / predict_proba / loss_history."""

    def __init__(self, inner, weight_mode):
        self.inner = inner
        self.weight_mode = weight_mode

    def fit(self, X, y, sample_weight=None):
        if self.weight_mode == "class_weight":
            self.inner.fit(X, y, class_weight="balanced")
        else:
            self.inner.fit(X, y, sample_weight=sample_weight)
        return self

    def predict_proba(self, X):
        return self.inner.predict_proba(X)

    @property
    def loss_history(self):
        return list(getattr(self.inner, "history", []) or [])


def build(name: str, **hp):
    p = {**ALGORITHMS[name][0], **hp}
    if name == "Linear Regression":
        return LinearProbability(**p)
    if name == "Gradient Descent":
        return BatchGDSoftmax(**p)
    if name == "Logistic Regression":
        return _Wrap(SoftmaxRegression(K, seed=42, **p), "class_weight")
    if name == "SVM":
        return _Wrap(LinearSVM(K, seed=42, **p), "sample")
    if name == "KNN":
        return _Wrap(KNN(n_classes=K, seed=42, **p), "sample")
    if name == "Decision Tree":
        return _Wrap(DecisionTree(n_classes=K, seed=42, **p), "sample")
    if name == "Random Forest":
        return _Wrap(RandomForest(n_classes=K, seed=42, **p), "sample")
    if name == "Gradient Boosting":
        return _Wrap(GradientBoosting(n_classes=K, seed=42, **p), "sample")
    raise KeyError(name)
