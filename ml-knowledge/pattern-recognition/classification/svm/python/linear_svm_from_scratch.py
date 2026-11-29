"""Primal linear soft-margin SVM trained by full-batch subgradient descent.

Input rows are observations. Binary labels must be exactly -1 and +1.
The objective is 0.5*||w||^2 + C*mean(max(0, 1-y*(Xw+b))).
"""
import numpy as np


def linear_svm_from_scratch(X, y, C=1.0, learning_rate=0.01, epochs=2000,
                            random_state=42):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)
    if X.ndim != 2 or y.size != X.shape[0] or X.shape[0] == 0:
        raise ValueError("X must be a non-empty matrix matching y")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("X and y must contain finite values")
    if set(np.unique(y)) != {-1.0, 1.0}:
        raise ValueError("Labels must be encoded exactly as -1 and +1")
    if C <= 0 or learning_rate <= 0 or epochs < 1:
        raise ValueError("C and learning_rate must be positive; epochs must be >= 1")
    w = np.zeros(X.shape[1], dtype=float)
    b = 0.0
    objective = np.empty(epochs)
    for epoch in range(epochs):
        active = y * (X @ w + b) < 1.0
        grad_w = w - (C / X.shape[0]) * (X[active].T @ y[active])
        grad_b = -(C / X.shape[0]) * y[active].sum()
        rate = learning_rate / np.sqrt(1.0 + epoch / 100.0)
        w -= rate * grad_w
        b -= rate * grad_b
        objective[epoch] = 0.5 * (w @ w) + C * np.maximum(
            0.0, 1.0 - y * (X @ w + b)).mean()
    return {"coef": w, "intercept": float(b), "objective": objective}


def decision_function(model, X):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] != model["coef"].size:
        raise ValueError("X feature count does not match fitted model")
    return X @ model["coef"] + model["intercept"]


def predict(model, X):
    return np.where(decision_function(model, X) >= 0.0, 1.0, -1.0)
