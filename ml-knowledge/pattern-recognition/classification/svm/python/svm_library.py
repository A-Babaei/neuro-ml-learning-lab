"""Validated scikit-learn SVM classification helpers."""
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC, NuSVC, OneClassSVM


def _inputs(X, y):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).reshape(-1)
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[0] != y.size:
        raise ValueError("X must be a non-empty 2-D matrix matching y")
    if not np.isfinite(X).all() or np.unique(y).size < 2:
        raise ValueError("X must be finite and y must contain at least two classes")
    return X, y


def fit_svm(X, y, kernel="rbf", C=1.0, gamma="scale", degree=3,
            class_weight=None, random_state=42, probability=False, scale=True):
    X, y = _inputs(X, y)
    if C <= 0 or degree < 1:
        raise ValueError("C must be positive and degree must be >= 1")
    estimator = SVC(kernel=kernel, C=C, gamma=gamma, degree=degree,
                    class_weight=class_weight, probability=probability,
                    random_state=random_state)
    return make_pipeline(StandardScaler(), estimator) if scale else estimator


def fit_linear_svm(X, y, C=1.0, class_weight=None, random_state=42, scale=True):
    X, y = _inputs(X, y)
    estimator = LinearSVC(C=C, class_weight=class_weight,
                          random_state=random_state, max_iter=10000)
    return make_pipeline(StandardScaler(), estimator) if scale else estimator


def fit_nu_svm(X, y, nu=0.5, kernel="rbf", gamma="scale", scale=True):
    X, y = _inputs(X, y)
    estimator = NuSVC(nu=nu, kernel=kernel, gamma=gamma)
    return make_pipeline(StandardScaler(), estimator) if scale else estimator


def fit_one_class_svm(X, nu=0.05, kernel="rbf", gamma="scale", scale=True):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] == 0 or not np.isfinite(X).all():
        raise ValueError("X must be a finite non-empty 2-D matrix")
    estimator = OneClassSVM(nu=nu, kernel=kernel, gamma=gamma)
    return make_pipeline(StandardScaler(), estimator) if scale else estimator
