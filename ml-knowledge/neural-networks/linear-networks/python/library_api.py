"""Library API counterparts to the from-scratch NumPy examples."""
import numpy as np
from sklearn.linear_model import Perceptron, SGDClassifier, SGDRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def classification_estimators(seed=7):
    """Return common sklearn linear classifiers; fit only within training folds."""
    return {
        "perceptron": Perceptron(max_iter=1000,tol=1e-4,random_state=seed),
        "logistic_sgd": make_pipeline(StandardScaler(),SGDClassifier(loss="log_loss",max_iter=2000,tol=1e-4,random_state=seed)),
    }


def regression_estimators(alpha=1.0,seed=7):
    """Return a ridge model and an SGD squared-error model with scaling."""
    return {
        "ridge":make_pipeline(StandardScaler(),Ridge(alpha=alpha)),
        "sgd_squared_error":make_pipeline(StandardScaler(),SGDRegressor(loss="squared_error",penalty=None,max_iter=3000,tol=1e-5,random_state=seed)),
    }
