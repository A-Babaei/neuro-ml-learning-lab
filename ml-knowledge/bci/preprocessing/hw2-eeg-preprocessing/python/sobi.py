"""Small pedagogical SOBI implementation using joint diagonalization.

Input X has shape [channels, samples], is expected to be centered, and should
have full numerical rank after any deliberate channel/rank reduction. This is
not a drop-in replacement for EEGLAB's SOBI/acsobiro implementations.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import eigh


def _joint_diag_orthogonal(mats: np.ndarray, max_iter: int = 100, tol: float = 1e-8):
    """Jacobi rotations approximately jointly diagonalize symmetric matrices."""
    n = mats.shape[1]
    v = np.eye(n)
    mats = mats.copy()
    for _ in range(max_iter):
        largest = 0.0
        for p in range(n - 1):
            for q in range(p + 1, n):
                # Minimize summed squared off-diagonal entries under a 2-D rotation.
                a = mats[:, p, p] - mats[:, q, q]
                b = 2.0 * mats[:, p, q]
                g = np.array([a, b]).T
                gram = g.T @ g
                vals, vecs = eigh(gram)
                direction = vecs[:, np.argmax(vals)]
                theta = 0.5 * np.arctan2(direction[1], direction[0])
                c, s = np.cos(theta), np.sin(theta)
                # Sign and permutation of components are immaterial; choose the
                # rotation that decreases the aggregate off-diagonal norm.
                best = (np.inf, c, s)
                for sign in (-1.0, 1.0):
                    cc, ss = np.cos(sign * theta), np.sin(sign * theta)
                    r = np.eye(n)
                    r[p, p], r[q, q] = cc, cc
                    r[p, q], r[q, p] = -ss, ss
                    rotated = np.einsum("ab,kbc,cd->kad", r.T, mats, r, optimize=True)
                    score = np.sum(rotated[:, p, q] ** 2 + rotated[:, q, p] ** 2)
                    if score < best[0]:
                        best = (score, cc, ss)
                _, c, s = best
                if abs(s) > tol:
                    r = np.eye(n)
                    r[p, p], r[q, q] = c, c
                    r[p, q], r[q, p] = -s, s
                    mats = np.einsum("ab,kbc,cd->kad", r.T, mats, r, optimize=True)
                    v = v @ r
                    largest = max(largest, abs(s))
        if largest < tol:
            break
    return v


def sobi(X: np.ndarray, lags=(1, 2, 3, 5, 8, 13, 21), rank: int | None = None):
    """Return sources, unmixing, mixing for centered channels×samples X.

    The covariance matrices at the requested sample lags are jointly
    approximately diagonalized after whitening. Lag choice is data-dependent;
    inspect it for the signal's sampling rate and temporal structure.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] <= max(lags):
        raise ValueError("X must be [channels, samples] and longer than the largest lag.")
    X = X - X.mean(axis=1, keepdims=True)
    cov = X @ X.T / X.shape[1]
    vals, vecs = eigh(cov)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    if rank is None:
        tol = np.finfo(float).eps * max(X.shape) * vals[0]
        rank = int(np.sum(vals > tol))
    if rank < 1 or rank > len(vals):
        raise ValueError("rank must be between 1 and the number of channels.")
    vals, vecs = vals[:rank], vecs[:, :rank]
    whitening = (vecs / np.sqrt(vals)).T
    Z = whitening @ X
    mats = []
    for lag in lags:
        r = (Z[:, lag:] @ Z[:, :-lag].T) / (Z.shape[1] - lag)
        mats.append((r + r.T) / 2.0)
    U = _joint_diag_orthogonal(np.stack(mats))
    W = U.T @ whitening
    sources = W @ X
    mixing = np.linalg.pinv(W)
    return sources, W, mixing
