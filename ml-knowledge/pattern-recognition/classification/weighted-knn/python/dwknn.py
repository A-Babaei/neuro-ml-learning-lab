"""Standalone Dudani linear distance-weighted K-nearest-neighbor classifier."""

from __future__ import annotations

import numpy as np


def dwknn_classify(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    k: int = 5,
    metric: str = "euclidean",
    minkowski_p: float = 5.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Classify test rows with Dudani's normalized linear distance weights.

    The nearest selected point receives the largest raw weight and the farthest
    receives zero. Equal selected distances fall back to uniform voting.
    Returns predictions, class scores, sorted classes, and training row indices.
    This function is independent of weighted_knn.py.
    """
    X_train = np.asarray(X_train, dtype=float)
    X_test = np.asarray(X_test, dtype=float)
    y_train = np.asarray(y_train).reshape(-1)
    if X_train.ndim != 2 or X_train.shape[0] == 0:
        raise ValueError("X_train must be a non-empty 2-D array.")
    if X_test.ndim != 2 or X_test.shape[1] != X_train.shape[1]:
        raise ValueError("X_test must be 2-D and have the same feature count as X_train.")
    if len(y_train) != len(X_train):
        raise ValueError("Provide one y_train label for every row of X_train.")
    if not np.isfinite(X_train).all() or not np.isfinite(X_test).all():
        raise ValueError("Feature arrays must contain only finite values.")
    if not isinstance(k, (int, np.integer)) or not 1 <= k <= len(X_train):
        raise ValueError("k must be between 1 and the number of training rows.")
    if not np.isfinite(minkowski_p) or minkowski_p <= 0:
        raise ValueError("minkowski_p must be finite and positive.")

    classes = np.unique(y_train)
    scores = np.zeros((len(X_test), len(classes)), dtype=float)
    neighbor_indices = np.empty((len(X_test), k), dtype=int)
    predictions = np.empty(len(X_test), dtype=y_train.dtype)
    for query_index, query in enumerate(X_test):
        distances = _distances(query, X_train, metric, minkowski_p)
        indices = np.argsort(distances, kind="stable")[:k]
        selected_distances = distances[indices]
        neighbor_indices[query_index] = indices
        span = selected_distances[-1] - selected_distances[0]
        if span == 0:
            weights = np.full(k, 1.0 / k)
        else:
            weights = (selected_distances[-1] - selected_distances) / span
            weight_sum = weights.sum()
            weights = weights / weight_sum if weight_sum > 0 else np.full(k, 1.0 / k)
        neighbor_labels = y_train[indices]
        for class_index, label in enumerate(classes):
            scores[query_index, class_index] = weights[neighbor_labels == label].sum()
        predictions[query_index] = classes[np.argmax(scores[query_index])]
    return predictions, scores, classes, neighbor_indices


def _distances(query: np.ndarray, rows: np.ndarray, metric: str, p: float) -> np.ndarray:
    if metric not in {"euclidean", "manhattan", "chebyshev", "minkowski", "cosine", "correlation"}:
        raise ValueError("Unsupported metric.")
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
