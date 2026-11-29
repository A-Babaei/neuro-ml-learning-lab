"""Run the reproducible 2-D, three-cloud K-means teaching example."""

import numpy as np
import matplotlib.pyplot as plt

from kmeans_clustering import kmeans_clustering


def main() -> None:
    rng = np.random.default_rng(42)
    X = np.vstack(
        [
            rng.normal(loc=[2, 2], scale=1, size=(100, 2)),
            rng.normal(loc=[-2, -2], scale=1, size=(100, 2)),
            rng.normal(loc=[2, -2], scale=1, size=(100, 2)),
        ]
    )
    labels, centers, info = kmeans_clustering(X, n_clusters=3, random_state=42)
    print(
        f"Converged: {info['converged']} | Iterations: {info['iterations']} "
        f"| Inertia: {info['inertia']:.3f}"
    )
    print("Cluster sizes:", info["cluster_sizes"])

    for cluster in range(3):
        points = X[labels == cluster]
        plt.scatter(points[:, 0], points[:, 1], s=28, label=f"Cluster {cluster}")
    plt.scatter(centers[:, 0], centers[:, 1], marker="x", c="black", s=150, linewidths=3, label="Centroids")
    plt.title("K-means clustering")
    plt.xlabel("X1")
    plt.ylabel("X2")
    plt.grid(True, alpha=0.3)
    plt.axis("equal")
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
