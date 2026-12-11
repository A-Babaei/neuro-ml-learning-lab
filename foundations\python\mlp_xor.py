"""Two-layer MLP for XOR, implemented with NumPy and explicit backpropagation."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def sigmoid(z):
    z = np.clip(z, -40, 40)
    return 1.0 / (1.0 + np.exp(-z))


def train_xor(seed=7, epochs=8000, learning_rate=0.25, hidden=4):
    X = np.array([[0.,0.],[0.,1.],[1.,0.],[1.,1.]])
    y = np.array([[0.],[1.],[1.],[0.]])
    rng = np.random.default_rng(seed)
    # Small random initialization breaks hidden-unit symmetry.
    W1 = rng.normal(0, 0.7, (2, hidden)); b1 = np.zeros((1, hidden))
    W2 = rng.normal(0, 0.7, (hidden, 1)); b2 = np.zeros((1, 1))
    losses = []
    for _ in range(epochs):
        z1 = X @ W1 + b1
        a1 = np.tanh(z1)
        z2 = a1 @ W2 + b2
        p = sigmoid(z2)
        loss = -np.mean(y*np.log(p+1e-12)+(1-y)*np.log(1-p+1e-12))
        losses.append(float(loss))
        # For sigmoid output + binary cross entropy, dL/dz2 = p-y.
        d2 = (p-y)/len(X)
        gW2 = a1.T @ d2; gb2 = d2.sum(axis=0, keepdims=True)
        d1 = (d2 @ W2.T) * (1-a1*a1)
        gW1 = X.T @ d1; gb1 = d1.sum(axis=0, keepdims=True)
        W2 -= learning_rate*gW2; b2 -= learning_rate*gb2
        W1 -= learning_rate*gW1; b1 -= learning_rate*gb1
    model = (W1,b1,W2,b2)
    return X,y,model,np.asarray(losses)


def predict(model, X):
    W1,b1,W2,b2=model
    return sigmoid(np.tanh(X@W1+b1)@W2+b2)


def main():
    X,y,model,losses=train_xor()
    probs=predict(model,X)
    print("probabilities:",np.round(probs.ravel(),4).tolist())
    print("classes:",(probs.ravel()>=0.5).astype(int).tolist(),"final BCE:",float(losses[-1]))
    out=Path(__file__).resolve().parents[1]/"figures"; out.mkdir(exist_ok=True)
    grid=np.linspace(-.2,1.2,220); gx,gy=np.meshgrid(grid,grid)
    zz=predict(model,np.c_[gx.ravel(),gy.ravel()]).reshape(gx.shape)
    fig,axs=plt.subplots(1,2,figsize=(10,4.2),constrained_layout=True)
    axs[0].semilogy(np.maximum(losses,1e-12),color="#2869a6")
    axs[0].set(title="XOR training loss",xlabel="Epoch",ylabel="Binary cross-entropy")
    axs[0].grid(alpha=.25)
    axs[1].contourf(gx,gy,zz,levels=np.linspace(0,1,11),cmap="RdBu_r",alpha=.72)
    axs[1].contour(gx,gy,zz,levels=[.5],colors="black",linewidths=1.3)
    axs[1].scatter(X[:,0],X[:,1],c=y.ravel(),cmap="RdBu_r",vmin=0,vmax=1,s=100,edgecolors="white",linewidths=1.3)
    axs[1].set(title="MLP decision regions for XOR",xlabel="$x_1$",ylabel="$x_2$",xlim=(-.2,1.2),ylim=(-.2,1.2))
    fig.savefig(out/"mlp_xor.png",dpi=180); plt.close(fig)


if __name__=="__main__":
    main()
