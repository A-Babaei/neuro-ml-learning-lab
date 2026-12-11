"""Perceptron learning rule on a linearly separable 2-D AND dataset."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def train_perceptron(X, y, learning_rate=0.1, max_epochs=100):
    """Train a bias-augmented perceptron. Labels must be {-1,+1}."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    if X.ndim != 2 or y.shape != (len(X),) or not set(np.unique(y)).issubset({-1, 1}):
        raise ValueError("X must be [n_samples,n_features] and y must contain only -1/+1.")
    Xa = np.c_[X, np.ones(len(X))]
    w = np.zeros(Xa.shape[1])
    for epoch in range(max_epochs):
        errors = 0
        for xi, yi in zip(Xa, y):
            if yi * (w @ xi) <= 0:
                w += learning_rate * yi * xi
                errors += 1
        if errors == 0:
            return w[:-1], w[-1], epoch + 1
    return w[:-1], w[-1], max_epochs


def main():
    X = np.array([[0,0],[0,1],[1,0],[1,1]], dtype=float)
    y = np.array([-1,-1,-1,1])  # AND; positive means output 1
    w, b, epochs = train_perceptron(X, y)
    pred = np.where(X @ w + b >= 0, 1, -1)
    print(f"weights={w}, bias={b:.3f}, epochs={epochs}, predictions={pred.tolist()}")

    out = Path(__file__).resolve().parents[1] / "figures"
    out.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.5, 4.5), constrained_layout=True)
    colors = np.where(y == 1, "#c0392b", "#2463eb")
    ax.scatter(X[:,0], X[:,1], c=colors, s=90, edgecolors="white", linewidths=1.2)
    xx = np.linspace(-0.3,1.3,100)
    if abs(w[1]) > 1e-12:
        ax.plot(xx, -(w[0]*xx+b)/w[1], color="#222", label="learned boundary")
    ax.set(xlim=(-.3,1.3), ylim=(-.3,1.3), xlabel="$x_1$", ylabel="$x_2$", title="Perceptron: AND is linearly separable")
    ax.grid(alpha=.25); ax.legend(frameon=False)
    fig.savefig(out/"perceptron_and.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
