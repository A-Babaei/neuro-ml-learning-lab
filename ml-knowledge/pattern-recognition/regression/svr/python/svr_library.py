"""scikit-learn epsilon-SVR and NuSVR wrappers."""
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR, NuSVR

def fit_svr(X, y, kernel="rbf", C=1.0, epsilon=0.1, gamma="scale", degree=3, scale=True):
    X=np.asarray(X,dtype=float); y=np.asarray(y,dtype=float).reshape(-1)
    if X.ndim!=2 or X.shape[0]==0 or X.shape[0]!=y.size:
        raise ValueError("X must be a non-empty 2-D matrix matching y")
    if not np.isfinite(X).all() or not np.isfinite(y).all(): raise ValueError("X and y must be finite")
    if C<=0 or epsilon<0 or degree<1: raise ValueError("C>0, epsilon>=0, degree>=1 required")
    est=SVR(kernel=kernel,C=C,epsilon=epsilon,gamma=gamma,degree=degree)
    return make_pipeline(StandardScaler(),est) if scale else est

def fit_nu_svr(X,y,nu=0.5,kernel="rbf",C=1.0,gamma="scale",scale=True):
    X=np.asarray(X,dtype=float); y=np.asarray(y,dtype=float).reshape(-1)
    if X.ndim!=2 or X.shape[0]==0 or X.shape[0]!=y.size: raise ValueError("X must match y")
    est=NuSVR(nu=nu,kernel=kernel,C=C,gamma=gamma)
    return make_pipeline(StandardScaler(),est) if scale else est

