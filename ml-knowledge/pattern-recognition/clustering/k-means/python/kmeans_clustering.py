"""Small, dependency-light K-means implementation for learning and demos."""

from __future__ import annotations

import numpy as np


def kmeans_clustering(
    X: np.ndarray,
    n_clusters: int,
    max_iter: int = 300,
    tol: float = 1e-6,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Cluster rows of ``X`` using Lloyd's algorithm.

    Returns zero-based labels, centroids, and convergence/inertia diagnostics.
    Empty clusters are re-seeded at observations far from their nearest center.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X must be a non-empty 2-D array (rows are observations).")
    if not np.isfinite(X).all():
        raise ValueError("X must contain only finite values; impute missing values first.")
    n_samples = X.shape[0]
    if not isinstance(n_clusters, (int, np.integer)) or not 1 <= n_clusters <= n_samples:
        raise ValueError("n_clusters must be an integer between 1 and the number of rows in X.")
    if not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer.")
    if tol < 0 or not np.isfinite(tol):
        raise ValueError("tol must be finite and non-negative.")

    rng = np.random.default_rng(random_state)
    centroids = X[rng.choice(n_samples, size=n_clusters, replace=False)].copy()
    converged = False
    labels = np.zeros(n_samples, dtype=int)

    for iteration in range(1, max_iter + 1):
        old_centroids = centroids.copy()
        distances = _squared_distances(X, centroids)
        labels = np.argmin(distances, axis=1)

        for cluster in range(n_clusters):
            members = X[labels == cluster]
            if len(members):
                centroids[cluster] = members.mean(axis=0)
            else:
                nearest = distances.min(axis=1)
                farthest = int(np.argmax(nearest))
                centroids[cluster] = X[farthest]
                distances[farthest, :] = -np.inf

        if np.max(np.abs(centroids - old_centroids)) <= tol:
            converged = True
            break

    final_distances = _squared_distances(X, centroids)
    labels = np.argmin(final_distances, axis=1)
    inertia = float(final_distances[np.arange(n_samples), labels].sum())
    sizes = np.bincount(labels, minlength=n_clusters)
    info: dict[str, object] = {
        "iterations": iteration,
        "converged": converged,
        "inertia": inertia,
        "cluster_sizes": sizes,
    }
    return labels, centroids, info


def _squared_distances(X: np.ndarray, centers: np.ndarray) -> np.ndarray:
    distances = (X * X).sum(axis=1, keepdims=True)
    distances += (centers * centers).sum(axis=1)[None, :]
    distances -= 2.0 * X @ centers.T
    return np.maximum(distances, 0.0)
