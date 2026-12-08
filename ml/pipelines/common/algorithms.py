"""The eight course algorithms behind one interface, for any number of classes.

    model = build(name, n_classes, **hyperparameters)
    model.fit(X, y, sample_weight)
    model.predict_proba(X)          # n × n_classes
    model.loss_history              # training loss per epoch / iteration, when the model has one

Same implementations as ml/pipelines/size_fit_renttherunway/models.py (NumPy, from scratch in
ml/common/np_ml.py), with the class count as a parameter so the smaller datasets can
use them. Default hyperparameters are scaled for a few thousand rows.
"""

from __future__ import annotations

import numpy as np

from common.np_ml import KNN, DecisionTree, GradientBoosting, LinearSVM, RandomForest, SoftmaxRegression, _softmax

NAMES = ["Linear Regression", "Logistic Regression", "Gradient Descent", "SVM", "KNN",
         "Decision Tree", "Random Forest", "Gradient Boosting"]

DESCRIPTION = {
    "Linear Regression": "least squares on each class's 0/1 indicator (linear probability model)",
    "Logistic Regression": "logistic / softmax regression trained by mini-batch stochastic gradient descent",
    "Gradient Descent": "the same model trained by plain full-batch gradient descent",
    "SVM": "linear support vector machine, hinge loss",
    "KNN": "k nearest neighbours, distance-weighted vote",
    "Decision Tree": "single CART tree, Gini impurity",
    "Random Forest": "bagged trees with random feature subsets",
    "Gradient Boosting": "trees added one at a time, each fitted to the gradient of the loss (XGBoost-style)",
}


def defaults(n_rows: int) -> dict:
    """Starting hyperparameters scaled to the training size."""
    leaf = max(5, n_rows // 400)
    return {
        "Linear Regression": {"l2": 1.0},
        "Logistic Regression": {"lr": 0.3, "l2": 1e-4, "epochs": 80, "batch_size": 256},
        "Gradient Descent": {"lr": 0.5, "l2": 1e-4, "iterations": 400},
        "SVM": {"lr": 0.1, "l2": 1e-4, "epochs": 80, "batch_size": 256},
        "KNN": {"k": 25, "n_prototypes": min(n_rows, 8000)},
        "Decision Tree": {"max_depth": 6, "min_leaf": leaf * 2},
        "Random Forest": {"n_estimators": 60, "max_depth": 8, "min_leaf": leaf, "max_features": 4},
        "Gradient Boosting": {"n_estimators": 80, "learning_rate": 0.1, "max_depth": 3, "min_leaf": leaf * 2},
    }


class LinearProbability:
    """One ridge regression per class on the 0/1 indicator; scores clipped and normalised."""

    def __init__(self, n_classes, l2=1.0):
        self.k, self.l2 = n_classes, l2
        self.coef_ = None
        self.loss_history = []

    def fit(self, X, y, sample_weight=None):
        w = np.ones(len(y)) if sample_weight is None else sample_weight
        Xb = np.hstack([np.ones((len(X), 1)), X])
        Y = np.eye(self.k)[y]
        reg = self.l2 * np.eye(Xb.shape[1])
        reg[0, 0] = 0
        self.coef_ = np.linalg.solve(Xb.T @ (Xb * w[:, None]) + reg, Xb.T @ (Y * w[:, None]))
        self.loss_history = [float((w * ((Xb @ self.coef_ - Y) ** 2).sum(axis=1)).sum() / w.sum())]
        return self

    def predict_proba(self, X):
        s = np.clip(np.hstack([np.ones((len(X), 1)), X]) @ self.coef_, 1e-3, None)
        return s / s.sum(axis=1, keepdims=True)


class BatchGDSoftmax:
    """Softmax (logistic) regression with full-batch gradient descent."""

    def __init__(self, n_classes, lr=0.5, l2=1e-4, iterations=300):
        self.k, self.lr, self.l2, self.iterations = n_classes, lr, l2, iterations
        self.W = self.b = None
        self.loss_history = []

    def fit(self, X, y, sample_weight=None):
        n, d = X.shape
        sw = np.ones(n) if sample_weight is None else sample_weight
        Y = np.eye(self.k)[y]
        self.W, self.b = np.zeros((d, self.k)), np.zeros(self.k)
        self.loss_history = []
        for _ in range(self.iterations):
            P = _softmax(X @ self.W + self.b)
            G = (P - Y) * sw[:, None] / sw.sum()
            self.W -= self.lr * (X.T @ G + self.l2 * self.W)
            self.b -= self.lr * G.sum(axis=0)
            self.loss_history.append(float(-(sw * np.log((P * Y).sum(axis=1) + 1e-12)).sum() / sw.sum()))
        return self

    def predict_proba(self, X):
        return _softmax(X @ self.W + self.b)


class _Wrap:
    def __init__(self, inner, weight_mode):
        self.inner, self.weight_mode = inner, weight_mode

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


def build(name: str, n_classes: int, **hp):
    k = n_classes
    if name == "Linear Regression":
        return LinearProbability(k, **hp)
    if name == "Gradient Descent":
        return BatchGDSoftmax(k, **hp)
    if name == "Logistic Regression":
        return _Wrap(SoftmaxRegression(k, seed=42, **hp), "class_weight")
    if name == "SVM":
        return _Wrap(LinearSVM(k, seed=42, **hp), "sample")
    if name == "KNN":
        return _Wrap(KNN(n_classes=k, seed=42, **hp), "sample")
    if name == "Decision Tree":
        return _Wrap(DecisionTree(n_classes=k, seed=42, **hp), "sample")
    if name == "Random Forest":
        return _Wrap(RandomForest(n_classes=k, seed=42, **hp), "sample")
    if name == "Gradient Boosting":
        return _Wrap(GradientBoosting(n_classes=k, seed=42, **hp), "sample")
    raise KeyError(name)


def tune_threshold(y_val, p_pos, grid=None) -> float:
    """Binary decision threshold on P(positive) that maximises F1 on the validation set."""
    grid = np.arange(0.05, 0.951, 0.01) if grid is None else grid
    best_t, best_f = 0.5, -1.0
    for t in grid:
        pred = p_pos >= t
        tp = int((pred & (y_val == 1)).sum())
        fp = int((pred & (y_val == 0)).sum())
        fn = int((~pred & (y_val == 1)).sum())
        f = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        if f > best_f:
            best_t, best_f = float(t), f
    return round(best_t, 2)
