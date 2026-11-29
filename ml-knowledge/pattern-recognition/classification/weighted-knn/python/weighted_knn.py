"""KNN, weighted KNN, and Dudani distance-weighted KNN using NumPy only."""

from __future__ import annotations

import numpy as np


def weighted_knn_classify(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    k: int = 5,
    metric: str = "euclidean",
    weighting: str = "inverse",
    sigma: float = 1.0,
    minkowski_p: float = 5.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Predict labels for rows in X_test.

    Returns (predictions, class_scores, sorted_classes, neighbor_indices).
    Exact-distance matches vote equally among themselves and exclude nonmatches.
    """
    X_train = np.asarray(X_train, dtype=float)
    X_test = np.asarray(X_test, dtype=float)
    y_train = np.asarray(y_train).reshape(-1)
    if X_train.ndim != 2 or X_test.ndim != 2 or X_train.shape[1] != X_test.shape[1]:
        raise ValueError("X_train and X_test must be 2-D with the same feature count.")
    if len(y_train) != len(X_train) or len(X_train) == 0:
        raise ValueError("Provide one y_train label for every non-empty training row.")
    if not np.isfinite(X_train).all() or not np.isfinite(X_test).all():
        raise ValueError("Feature arrays must contain finite values; handle missing values first.")
    if not isinstance(k, (int, np.integer)) or not 1 <= k <= len(X_train):
        raise ValueError("k must be an integer between 1 and the number of training rows.")
    if metric not in {"euclidean", "manhattan", "chebyshev", "minkowski", "cosine", "correlation"}:
        raise ValueError("Unsupported metric. See the README for supported names.")
    if weighting not in {"uniform", "inverse", "gaussian", "dudani"}:
        raise ValueError("weighting must be 'uniform', 'inverse', 'gaussian', or 'dudani'.")
    if sigma <= 0 or not np.isfinite(sigma):
        raise ValueError("sigma must be finite and positive.")
    if minkowski_p <= 0 or not np.isfinite(minkowski_p):
        raise ValueError("minkowski_p must be finite and positive.")

    classes = np.unique(y_train)
    scores = np.zeros((len(X_test), len(classes)), dtype=float)
    neighbor_indices = np.empty((len(X_test), k), dtype=int)

    for row, query in enumerate(X_test):
        distances = _distances(query, X_train, metric, minkowski_p)
        # Stable sorting makes equal-distance behavior reproducible by row order.
        indices = np.argsort(distances, kind="stable")[:k]
        neighbor_indices[row] = indices
        selected = distances[indices]
        weights = _weights(selected, weighting, sigma)
        total = weights.sum()
        if total == 0 or not np.isfinite(total):
            weights = np.full(k, 1.0 / k)
        else:
            weights = weights / total
        for class_index, label in enumerate(classes):
            scores[row, class_index] = weights[y_train[indices] == label].sum()

    predictions = classes[np.argmax(scores, axis=1)]
    return predictions, scores, classes, neighbor_indices


def _weights(distances: np.ndarray, weighting: str, sigma: float) -> np.ndarray:
    if weighting == "uniform":
        return np.full(len(distances), 1.0 / len(distances))
    exact = distances == 0
    if weighting == "inverse" and exact.any():
        return exact.astype(float) / exact.sum()
    if weighting == "inverse":
        raw = 1.0 / distances
    elif weighting == "gaussian":
        raw = np.exp(-0.5 * (distances / sigma) ** 2)
    else:  # Dudani's linear distance weighting over the selected k neighbors.
        span = distances[-1] - distances[0]
        if span == 0:
            return np.full(len(distances), 1.0 / len(distances))
        raw = (distances[-1] - distances) / span
    total = raw.sum()
    return raw / total if total > 0 and np.isfinite(total) else np.full(len(distances), 1.0 / len(distances))


def knn_classify(*args, **kwargs):
    """Plain KNN: every one of the selected neighbors casts an equal vote."""
    kwargs["weighting"] = "uniform"
    return weighted_knn_classify(*args, **kwargs)


def wknn_classify(*args, **kwargs):
    """WKNN using inverse-distance weights (the supplied script's classifier family)."""
    kwargs["weighting"] = "inverse"
    return weighted_knn_classify(*args, **kwargs)


def dwknn_classify(*args, **kwargs):
    """DWKNN using Dudani's linear distance weights."""
    kwargs["weighting"] = "dudani"
    return weighted_knn_classify(*args, **kwargs)


def _distances(query: np.ndarray, rows: np.ndarray, metric: str, p: float) -> np.ndarray:
    delta = rows - query
    absolute = np.abs(delta)
    if metric == "euclidean":
        return np.sqrt(np.sum(delta * delta, axis=1))
    if metric == "manhattan":
        return absolute.sum(axis=1)
    if metric == "chebyshev":
        return absolute.max(axis=1)
    if metric == "minkowski":
        return np.sum(absolute**p, axis=1) ** (1.0 / p)
    if metric == "cosine":
        denominator = np.linalg.norm(rows, axis=1) * np.linalg.norm(query)
        similarity = np.divide(rows @ query, denominator, out=np.zeros(len(rows)), where=denominator > 0)
        return np.clip(1.0 - similarity, 0.0, 2.0)

    centered_rows = rows - rows.mean(axis=1, keepdims=True)
    centered_query = query - query.mean()
    denominator = np.linalg.norm(centered_rows, axis=1) * np.linalg.norm(centered_query)
    correlation = np.divide(
        centered_rows @ centered_query,
        denominator,
        out=np.zeros(len(rows)),
        where=denominator > 0,
    )
    return np.clip(1.0 - correlation, 0.0, 2.0)
