"""Reproducible Naive Bayes demos and result figures."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB, ComplementNB

from naive_bayes_from_scratch import NaiveBayes

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parent / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)


def gaussian_demo():
    rng = np.random.default_rng(2026)
    means = [np.array([0., 0.]), np.array([3., 3.])]
    cov = np.array([[1., 0.5], [0.5, 6.]])
    X = np.vstack([rng.multivariate_normal(m, cov, 100) for m in means])
    y = np.repeat([0, 1], 100)
    Xt, Xv, yt, yv = train_test_split(X, y, test_size=.30, random_state=17, stratify=y)
    model = NaiveBayes("gaussian", var_smoothing=1e-8).fit(Xt, yt)
    acc = accuracy_score(yv, model.predict(Xv))

    pad = .8
    x0, x1 = X[:, 0].min() - pad, X[:, 0].max() + pad
    y0, y1 = X[:, 1].min() - pad, X[:, 1].max() + pad
    xx, yy = np.meshgrid(np.linspace(x0, x1, 280), np.linspace(y0, y1, 280))
    zz = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
    ax.contourf(xx, yy, zz, alpha=.16, cmap="coolwarm", levels=[-.5, .5, 1.5])
    for c, color, name in [(0, "#d1495b", "Class 0"), (1, "#2364aa", "Class 1")]:
        ax.scatter(Xv[yv == c, 0], Xv[yv == c, 1], c=color, marker="o" if c == 0 else "s",
                   edgecolors="black", linewidths=.4, label=f"{name} test samples", s=34)
    ax.set(title=f"Scratch Gaussian Naive Bayes (held-out accuracy = {acc:.3f})",
           xlabel="Feature 1", ylabel="Feature 2")
    ax.legend(frameon=True)
    ax.grid(alpha=.2)
    fig.savefig(ASSETS / "gaussian_nb_decision_regions.png", dpi=170)
    plt.close(fig)
    return X, y


def variants_demo():
    # A common synthetic binary task is transformed into the data domains
    # expected by the discrete likelihoods; every model uses the same split.
    X, y = make_classification(n_samples=1000, n_features=24, n_informative=12,
                               n_redundant=4, n_clusters_per_class=2,
                               class_sep=1.25, random_state=2026)
    X = (X - X.min(axis=0))
    X = X / np.maximum(X.max(axis=0), 1e-12)
    X_count = np.rint(X * 8).astype(int)
    X_binary = (X > .5).astype(int)
    train_idx, test_idx, y_train, y_test = train_test_split(
        np.arange(len(y)), y, test_size=.3, random_state=17, stratify=y)
    estimators = {
        "GaussianNB": (GaussianNB(), X),
        "MultinomialNB": (MultinomialNB(alpha=1.0), X_count),
        "BernoulliNB": (BernoulliNB(alpha=1.0), X_binary),
        "ComplementNB": (ComplementNB(alpha=1.0), X_count),
    }
    scores = {}
    for name, (estimator, data) in estimators.items():
        estimator.fit(data[train_idx], y_train)
        scores[name] = accuracy_score(y_test, estimator.predict(data[test_idx]))
    fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
    bars = ax.bar(scores.keys(), scores.values(), color=["#326891", "#3a9d78", "#e0a458", "#9b6bb3"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Held-out accuracy")
    ax.set_title("Naive Bayes variants on a fixed synthetic task")
    ax.tick_params(axis="x", rotation=12)
    ax.grid(axis="y", alpha=.2)
    for bar, value in zip(bars, scores.values()):
        ax.text(bar.get_x() + bar.get_width()/2, value + .015, f"{value:.3f}", ha="center")
    fig.savefig(ASSETS / "naive_bayes_variant_comparison.png", dpi=170)
    plt.close(fig)
    return scores


if __name__ == "__main__":
    gaussian_demo()
    scores = variants_demo()
    print("Saved figures to", ASSETS)
    for name, score in scores.items():
        print(f"{name}: held-out accuracy {score:.3f}")

