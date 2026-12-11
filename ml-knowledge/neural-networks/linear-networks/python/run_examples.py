"""Run linear-network examples and save small explanatory figures."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from linear_models import perceptron_fit, adaline_lms_fit, least_squares_fit


def main():
    out=Path(__file__).resolve().parents[1]/"figures"; out.mkdir(exist_ok=True)
    # 2-D separable synthetic classification.
    rng=np.random.default_rng(12)
    X0=rng.normal(loc=(-1.0,-.8),scale=.45,size=(50,2)); X1=rng.normal(loc=(1.,.8),scale=.45,size=(50,2))
    X=np.vstack([X0,X1]); y=np.r_[-np.ones(len(X0)),np.ones(len(X1))]
    w,b,errors=perceptron_fit(X,y,learning_rate=.1,max_epochs=100,shuffle=True,seed=3)
    fig,ax=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    ax[0].scatter(X0[:,0],X0[:,1],label="class -1",alpha=.8); ax[0].scatter(X1[:,0],X1[:,1],label="class +1",alpha=.8)
    xx=np.linspace(X[:,0].min()-.3,X[:,0].max()+.3,100)
    if abs(w[1])>1e-10: ax[0].plot(xx,-(w[0]*xx+b)/w[1],"k",label="perceptron boundary")
    ax[0].set(title="Perceptron: separable data",xlabel="$x_1$",ylabel="$x_2$"); ax[0].grid(alpha=.25); ax[0].legend(frameon=False)
    ax[1].plot(np.arange(1,len(errors)+1),errors,marker="o",color="#2869a6")
    ax[1].set(title="Mistakes by epoch",xlabel="Epoch",ylabel="Mistake updates"); ax[1].grid(alpha=.25)
    fig.savefig(out/"perceptron_separable.png",dpi=180); plt.close(fig)

    # Noisy linear regression: compare LMS trajectory and batch LS/ridge solutions.
    rng=np.random.default_rng(9); xr=np.linspace(-2,2,100)[:,None]; yr=1.6*xr[:,0]-.4+rng.normal(0,.35,len(xr))
    wm,bm,loss=adaline_lms_fit(xr,yr,learning_rate=.02,epochs=120)
    wl,bl=least_squares_fit(xr,yr); wr,br=least_squares_fit(xr,yr,ridge=8.0)
    fig,ax=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    ax[0].scatter(xr[:,0],yr,s=20,alpha=.55,label="observations")
    for w0,b0,name in [(wm,bm,"LMS final"),(wl,bl,"least squares"),(wr,br,"ridge")]: ax[0].plot(xr[:,0],xr[:,0]*w0+b0,label=name)
    ax[0].set(title="Linear regression fits",xlabel="$x$",ylabel="$y$"); ax[0].grid(alpha=.25); ax[0].legend(frameon=False)
    ax[1].semilogy(np.maximum(loss,1e-12),color="#bc4b39")
    ax[1].set(title="Online LMS training objective",xlabel="Epoch",ylabel=r"$\frac{1}{2N}\sum_i e_i^2$"); ax[1].grid(alpha=.25)
    fig.savefig(out/"lms_least_squares.png",dpi=180); plt.close(fig)
    print(f"perceptron converged in {len(errors)} epochs; last epoch mistakes={errors[-1]}")
    print(f"LMS final loss={loss[-1]:.5f}; LS slope/intercept=({wl[0]:.3f},{bl:.3f}); ridge=({wr[0]:.3f},{br:.3f})")


if __name__=="__main__": main()
