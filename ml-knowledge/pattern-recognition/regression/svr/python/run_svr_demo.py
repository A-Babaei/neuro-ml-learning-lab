"""Fit an RBF SVR to a noisy nonlinear curve and compare two solvers."""
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error
from svr_library import fit_svr
from svr_from_scratch import svr_from_scratch, predict

rng=np.random.default_rng(12)
X=np.linspace(-5,5,100).reshape(-1,1)
y=0.25+0.95*np.exp(-((X[:,0]-0.25)/1.15)**2)+rng.normal(0,0.11,X.shape[0])
library=fit_svr(X,y,C=10,epsilon=0.08,kernel="rbf",gamma=0.35,scale=False).fit(X,y)
scratch=svr_from_scratch(X,y,C=10,epsilon=0.08,kernel="rbf",gamma=0.35)
for name,pred in (("scikit-learn",library.predict(X)),("dual QP",predict(scratch,X))):
    print(name,"MAE",mean_absolute_error(y,pred),"RMSE",mean_squared_error(y,pred)**0.5)

