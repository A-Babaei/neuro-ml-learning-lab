"""Compare scikit-learn KMeans with the complete Lloyd implementation."""

import numpy as np
import matplotlib.pyplot as plt

from kmeans_clustering import kmeans_clustering
from kmeans_library import kmeans_library


def main() -> None:
    rng = np.random.default_rng(42)
    X = np.vstack(
        [
            rng.normal(loc=[2, 2], scale=1, size=(100, 2)),
            rng.normal(loc=[-2, -2], scale=1, size=(100, 2)),
            rng.normal(loc=[2, -2], scale=1, size=(100, 2)),
        ]
    )
    labels_manual, centers_manual, info_manual = kmeans_clustering(
        X, n_clusters=3, random_state=42
    )
    labels_library, centers_library, info_library = kmeans_library(
        X, n_clusters=3, n_init=10, random_state=42
    )
    print(
        f"From scratch: inertia {info_manual['inertia']:.3f} | "
        f"iterations {info_manual['iterations']} | converged {info_manual['converged']}"
    )
    print(
        f"scikit-learn: inertia {info_library['inertia']:.3f} | "
        f"iterations {info_library['iterations']} | restarts {info_library['restarts']}"
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)
    approaches = [
        (axes[0], labels_manual, centers_manual, "Lloyd implementation from scratch"),
        (axes[1], labels_library, centers_library, "scikit-learn KMeans"),
    ]
    for axis, labels, centers, title in approaches:
        for cluster in range(3):
            points = X[labels == cluster]
            axis.scatter(points[:, 0], points[:, 1], s=24, label=f"Cluster {cluster}")
        axis.scatter(
            centers[:, 0], centers[:, 1], marker="x", c="black", s=140,
            linewidths=2.5, label="Centroids"
        )
        axis.set(title=title, xlabel="X1", ylabel="X2")
        axis.grid(True, alpha=0.3)
        axis.axis("equal")
        axis.legend()
    plt.show()


if __name__ == "__main__":
    main()
