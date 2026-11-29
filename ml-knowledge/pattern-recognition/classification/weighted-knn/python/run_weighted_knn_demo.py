"""Generated two-dimensional example for the weighted KNN classifier."""

import numpy as np
import matplotlib.pyplot as plt

from weighted_knn import weighted_knn_classify


def main() -> None:
    rng = np.random.default_rng(17)
    centers = np.array([[-1.5, -0.5], [1.5, -0.5], [0.0, 1.5]])
    X_train = np.vstack([rng.normal(center, 0.65, size=(50, 2)) for center in centers])
    y_train = np.repeat(np.arange(1, 4), 50)
    X_test = np.array([[0.8, 0.0]])

    predicted, scores, classes, neighbors = weighted_knn_classify(
        X_train, y_train, X_test, k=15, metric="euclidean", weighting="inverse"
    )
    print("Predicted class:", predicted[0])
    print("Class scores:", dict(zip(classes.tolist(), scores[0].round(3).tolist())))
    print("Selected training row indices:", neighbors[0])

    plt.scatter(X_train[:, 0], X_train[:, 1], c=y_train, cmap="viridis", s=28, alpha=0.75)
    plt.scatter(*X_test[0], marker="x", c="red", s=150, linewidths=3, label="Query")
    plt.title("Weighted K-nearest neighbors")
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
