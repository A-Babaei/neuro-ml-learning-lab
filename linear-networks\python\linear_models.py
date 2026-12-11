"""Educational linear-network algorithms implemented with NumPy."""
from __future__ import annotations
import numpy as np


def _validate_xy(X, y):
    X=np.asarray(X,dtype=float); y=np.asarray(y,dtype=float).reshape(-1)
    if X.ndim!=2 or len(X)!=len(y) or len(X)==0: raise ValueError("X must be [n,d] and match nonempty y.")
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)): raise ValueError("Inputs must be finite.")
    return X,y


def perceptron_fit(X,y,learning_rate=0.1,max_epochs=100,shuffle=False,seed=0):
    """Online perceptron for labels {-1,+1}; returns (w,b,history)."""
    X,y=_validate_xy(X,y)
    if not set(np.unique(y)).issubset({-1.,1.}): raise ValueError("Perceptron labels must be -1/+1.")
    if learning_rate<=0 or max_epochs<1: raise ValueError("learning_rate and max_epochs must be positive.")
    rng=np.random.default_rng(seed); w=np.zeros(X.shape[1]); b=0.; errors=[]
    for _ in range(max_epochs):
        order=rng.permutation(len(y)) if shuffle else np.arange(len(y)); count=0
        for i in order:
            if y[i]*(X[i]@w+b)<=0:
                w+=learning_rate*y[i]*X[i]; b+=learning_rate*y[i]; count+=1
        errors.append(count)
        if count==0: break
    return w,b,np.asarray(errors)


def adaline_lms_fit(X,y,learning_rate=0.01,epochs=100,initial_weights=None,shuffle=False,seed=0):
    """Online LMS on squared error. Data should be scaled for stable steps."""
    X,y=_validate_xy(X,y)
    if learning_rate<=0 or epochs<1: raise ValueError("learning_rate and epochs must be positive.")
    w=np.zeros(X.shape[1]) if initial_weights is None else np.asarray(initial_weights,dtype=float).copy()
    if w.shape!=(X.shape[1],): raise ValueError("initial_weights must have shape [n_features].")
    b=0.; rng=np.random.default_rng(seed); losses=[]
    for _ in range(epochs):
        order=rng.permutation(len(y)) if shuffle else np.arange(len(y))
        for i in order:
            err=y[i]-(X[i]@w+b)
            w+=learning_rate*err*X[i]; b+=learning_rate*err
        residual=X@w+b-y
        losses.append(float(0.5*np.mean(residual**2)))
    return w,b,np.asarray(losses)


def least_squares_fit(X,y,ridge=0.0,penalize_intercept=False):
    """Solve batch LS/ridge by least-squares routines (never explicit inverse)."""
    X,y=_validate_xy(X,y); Xa=np.c_[X,np.ones(len(X))]
    if ridge<0: raise ValueError("ridge must be nonnegative.")
    if ridge==0:
        beta=np.linalg.lstsq(Xa,y,rcond=None)[0]
    else:
        P=np.eye(Xa.shape[1]);
        if not penalize_intercept: P[-1,-1]=0
        A=np.vstack([Xa,np.sqrt(ridge)*P]); target=np.r_[y,np.zeros(Xa.shape[1])]
        beta=np.linalg.lstsq(A,target,rcond=None)[0]
    return beta[:-1],float(beta[-1])
