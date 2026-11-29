"""K-means through scikit-learn's production implementation."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans


def kmeans_library(
    X: np.ndarray,
    n_clusters: int,
    max_iter: int = 300,
    n_init: int = 10,
    random_state: int = 42,
    tol: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Fit scikit-learn KMeans and return labels, centers, and diagnostics.

    Rows are observations and columns are features. Labels are zero-based.
    Multiple k-means++ initializations are run; the lowest-inertia fit is kept.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X must be a non-empty 2-D array (rows are observations).")
    if not np.isfinite(X).all():
        raise ValueError("X must contain only finite values; impute missing values first.")
    if not isinstance(n_clusters, (int, np.integer)) or not 1 <= n_clusters <= X.shape[0]:
        raise ValueError("n_clusters must be an integer between 1 and the number of rows in X.")
    if not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer.")
    if not isinstance(n_init, (int, np.integer)) or n_init < 1:
        raise ValueError("n_init must be a positive integer.")
    if not np.isfinite(tol) or tol < 0:
        raise ValueError("tol must be finite and non-negative.")

    model = KMeans(
        n_clusters=n_clusters,
        init="k-means++",
        n_init=n_init,
        max_iter=max_iter,
        tol=tol,
        random_state=random_state,
        algorithm="lloyd",
    ).fit(X)
    info: dict[str, object] = {
        "iterations": int(model.n_iter_),
        "converged": model.n_iter_ < max_iter,
        "inertia": float(model.inertia_),
        "cluster_sizes": np.bincount(model.labels_, minlength=n_clusters),
        "initialization": "k-means++",
        "restarts": n_init,
    }
    return model.labels_, model.cluster_centers_, info
