# Clustering

Clustering groups observations without using known class labels. The method chosen should match the data geometry, distance measure, and scientific question.

## Methods

- [K-means](k-means/README.md): partitions numeric observations into a chosen number of compact, centroid-based groups.

## Suggested workflow

1. Inspect observations, missing values, units, and feature distributions.
2. Scale features when their units or ranges differ substantially.
3. Choose candidate cluster counts using domain knowledge and diagnostics such as inertia and silhouette score.
4. Repeat stochastic methods with multiple initializations and compare stability.
5. Interpret clusters in the original feature space; a cluster label is a grouping, not a ground-truth class.
