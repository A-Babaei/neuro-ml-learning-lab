"""Small educational Naive Bayes implementations using NumPy only.

Inputs are row-major: X has shape (n_samples, n_features). The classifier
supports Gaussian, multinomial, Bernoulli, and categorical likelihoods.
"""
from __future__ import annotations

import numpy as np


class NaiveBayes:
    """Naive Bayes learner for gaussian, multinomial, bernoulli, or categorical data."""

    def __init__(self, kind: str = "gaussian", alpha: float = 1.0,
                 var_smoothing: float = 1e-9, class_prior=None,
                 n_categories=None):
        self.kind = kind.lower()
        if self.kind not in {"gaussian", "multinomial", "bernoulli", "categorical"}:
            raise ValueError("kind must be gaussian, multinomial, bernoulli, or categorical")
        if alpha < 0 or var_smoothing < 0:
            raise ValueError("alpha and var_smoothing must be nonnegative")
        self.alpha = float(alpha)
        self.var_smoothing = float(var_smoothing)
        self.class_prior = class_prior
        self.n_categories = n_categories

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.size or X.shape[0] == 0:
            raise ValueError("X must be nonempty 2D data and y must match its rows")
        if not np.isfinite(X).all():
            raise ValueError("X must contain only finite values; handle missing data first")
        self.classes_, inverse, counts = np.unique(y, return_inverse=True, return_counts=True)
        self.n_features_in_ = X.shape[1]
        if self.class_prior is None:
            self.log_prior_ = np.log(counts / counts.sum())
        else:
            prior = np.asarray(self.class_prior, dtype=float)
            if prior.shape != counts.shape or np.any(prior <= 0) or not np.isfinite(prior).all():
                raise ValueError("class_prior must give one positive finite value per class")
            self.log_prior_ = np.log(prior / prior.sum())

        if self.kind == "gaussian":
            self.mean_ = np.vstack([X[inverse == k].mean(axis=0) for k in range(len(counts))])
            var = np.vstack([X[inverse == k].var(axis=0) for k in range(len(counts))])
            scale = max(float(np.var(X, axis=0).max()), 1.0)
            self.var_ = np.maximum(var, self.var_smoothing * scale)
        elif self.kind == "multinomial":
            if np.any(X < 0):
                raise ValueError("multinomial inputs must be nonnegative counts")
            self.feature_log_prob_ = np.vstack([
                np.log((X[inverse == k].sum(axis=0) + self.alpha) /
                       (X[inverse == k].sum() + self.alpha * X.shape[1]))
                for k in range(len(counts))])
        elif self.kind == "bernoulli":
            if not np.isin(X, [0, 1]).all():
                raise ValueError("bernoulli inputs must contain only 0/1 values")
            present = np.vstack([X[inverse == k].sum(axis=0) for k in range(len(counts))])
            n = counts[:, None]
            self.feature_prob_ = (present + self.alpha) / (n + 2 * self.alpha)
            self.feature_prob_ = np.clip(self.feature_prob_, 1e-15, 1 - 1e-15)
        else:
            if not np.equal(X, np.floor(X)).all() or np.any(X < 0):
                raise ValueError("categorical values must be nonnegative integer category codes")
            if self.n_categories is None:
                self.n_categories_ = np.max(X, axis=0).astype(int) + 1
            else:
                self.n_categories_ = np.broadcast_to(np.asarray(self.n_categories, dtype=int),
                                                     (X.shape[1],)).copy()
            if np.any(self.n_categories_ < 1) or np.any(X >= self.n_categories_[None, :]):
                raise ValueError("category code exceeds n_categories")
            self.category_log_prob_ = []
            for k in range(len(counts)):
                tables = []
                rows = X[inverse == k].astype(int)
                for j, ncat in enumerate(self.n_categories_):
                    freq = np.bincount(rows[:, j], minlength=ncat).astype(float)
                    prob = (freq + self.alpha) / (rows.shape[0] + self.alpha * ncat)
                    tables.append(np.log(np.maximum(prob, 1e-300)))
                self.category_log_prob_.append(tables)
        self.classes_count_ = counts
        return self

    def predict_log_proba(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X[None, :]
        if X.ndim != 2 or X.shape[1] != self.n_features_in_ or not np.isfinite(X).all():
            raise ValueError("X must be finite and have the same feature count used in fit")
        if self.kind == "gaussian":
            log_likelihood = -0.5 * np.sum(
                np.log(2 * np.pi * self.var_)[None, :, :] +
                (X[:, None, :] - self.mean_[None, :, :]) ** 2 / self.var_[None, :, :], axis=2)
        elif self.kind == "multinomial":
            if np.any(X < 0):
                raise ValueError("multinomial inputs must be nonnegative counts")
            log_likelihood = X @ self.feature_log_prob_.T
        elif self.kind == "bernoulli":
            if not np.isin(X, [0, 1]).all():
                raise ValueError("bernoulli inputs must contain only 0/1 values")
            logp = np.log(self.feature_prob_)
            logq = np.log1p(-self.feature_prob_)
            log_likelihood = X @ (logp - logq).T + logq.sum(axis=1)[None, :]
        else:
            if not np.equal(X, np.floor(X)).all() or np.any(X < 0):
                raise ValueError("categorical values must be nonnegative integer codes")
            log_likelihood = np.zeros((X.shape[0], len(self.classes_)))
            for k, tables in enumerate(self.category_log_prob_):
                for j, table in enumerate(tables):
                    if np.any(X[:, j] >= table.size):
                        raise ValueError("category code exceeds fitted category range")
                    log_likelihood[:, k] += table[X[:, j].astype(int)]
        scores = log_likelihood + self.log_prior_[None, :]
        maximum = scores.max(axis=1, keepdims=True)
        log_norm = maximum + np.log(np.exp(scores - maximum).sum(axis=1, keepdims=True))
        return scores - log_norm

    def predict_proba(self, X):
        return np.exp(self.predict_log_proba(X))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_log_proba(X), axis=1)]

