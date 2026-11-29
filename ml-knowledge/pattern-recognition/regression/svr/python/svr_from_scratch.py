"""Kernel epsilon-SVR dual with an explicit SciPy constrained optimization."""
import numpy as np
from scipy.optimize import minimize

def _kernel(A,B,kind,gamma,degree,coef0):
    dot=A@B.T
    if kind=="linear": return dot
    if kind=="rbf":
        d2=np.maximum((A*A).sum(1)[:,None]+(B*B).sum(1)[None,:]-2*dot,0)
        return np.exp(-gamma*d2)
    if kind=="poly": return (gamma*dot+coef0)**degree
    raise ValueError("kernel must be linear, rbf, or poly")

def svr_from_scratch(X,y,C=1.0,epsilon=0.1,kernel="rbf",gamma=None,degree=3,coef0=1.0,tolerance=1e-8,max_iterations=2000):
    X=np.asarray(X,dtype=float); y=np.asarray(y,dtype=float).reshape(-1)
    if X.ndim!=2 or X.shape[0]==0 or X.shape[0]!=y.size: raise ValueError("X must match y")
    if not np.isfinite(X).all() or not np.isfinite(y).all(): raise ValueError("X and y must be finite")
    if C<=0 or epsilon<0 or degree<1: raise ValueError("C>0, epsilon>=0, degree>=1 required")
    if gamma is None: gamma=1.0/X.shape[1]
    K=_kernel(X,X,kernel,gamma,degree,coef0); n=y.size
    Q=np.block([[K,-K],[-K,K]]); linear=np.r_[epsilon-y,epsilon+y]
    equality=np.r_[np.ones(n),-np.ones(n)]
    objective=lambda a: 0.5*a@Q@a+linear@a
    gradient=lambda a: Q@a+linear
    result=minimize(objective,np.zeros(2*n),jac=gradient,method="SLSQP",
        bounds=[(0.0,C)]*(2*n),constraints={"type":"eq","fun":lambda a:equality@a,"jac":lambda a:equality},
        options={"ftol":tolerance,"maxiter":max_iterations,"disp":False})
    if not result.success: raise RuntimeError("SVR dual optimization failed: "+result.message)
    coef=result.x[:n]-result.x[n:]; raw=K@coef
    free_positive=(result.x[:n]>tolerance)&(result.x[:n]<C-tolerance)
    free_negative=(result.x[n:]>tolerance)&(result.x[n:]<C-tolerance)
    bias_candidates=np.r_[y[free_positive]-epsilon-raw[free_positive],
                          y[free_negative]+epsilon-raw[free_negative]]
    bias=float(np.mean(bias_candidates)) if bias_candidates.size else float(np.median(y-raw))
    return {"X_train":X,"dual_coef":coef,"intercept":bias,"kernel":kernel,"gamma":gamma,
        "degree":degree,"coef0":coef0,"support_indices":np.flatnonzero(np.abs(coef)>tolerance),
        "optimizer_message":result.message,"iterations":result.nit,"dual_objective":float(result.fun)}

def predict(model,X):
    X=np.asarray(X,dtype=float)
    if X.ndim!=2 or X.shape[1]!=model["X_train"].shape[1]: raise ValueError("feature count mismatch")
    K=_kernel(model["X_train"],X,model["kernel"],model["gamma"],model["degree"],model["coef0"])
    return model["dual_coef"]@K+model["intercept"]

