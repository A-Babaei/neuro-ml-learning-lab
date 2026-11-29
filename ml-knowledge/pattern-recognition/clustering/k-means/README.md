# K-means Clustering

This project documents and extends the supplied university K-means example. It contains runnable MATLAB and Python implementations, the original MATLAB script and Word notes, the MATLAB figure, and the supplied PNG result.

## What it does

K-means partitions `N` numeric observations with `D` features into `K` clusters. It alternates between assigning each observation to its nearest centroid and replacing each centroid with the mean of its assigned observations. It minimizes the within-cluster sum of squared Euclidean distances (inertia), but can converge to a local optimum.

For observations `x_i`, assignments `z_i`, and centroids `mu_k`, its objective is:

`J = sum_i ||x_i - mu_(z_i)||^2`.

The sample in the supplied script combines three 2-D Gaussian clouds, with 100 points near each of `[2, 2]`, `[-2, -2]`, and `[2, -2]`, then requests `K = 3`. The saved plot shows points colored by their learned cluster and black crosses for the centroids. Colors and numeric cluster IDs are arbitrary; they do not encode known labels.

![Supplied K-means clustering result](assets/k-means-result.png)

## Contents

| Path | Purpose |
| --- | --- |
| `matlab/kmeans_clustering.m` | Self-contained Lloyd K-means function (MATLAB, no toolbox required) |
| `matlab/run_kmeans_demo.m` | Reproducible three-cloud example and plot |
| `python/kmeans_clustering.py` | NumPy implementation with the same algorithm and outputs |
| `python/run_kmeans_demo.py` | Reproducible example and plot |
| `assets/k-means-result.png` | Supplied rendered result |
| `references/K_Mean_original.m` | Original supplied script, preserved unchanged |
| `references/K-mean.docx` | Original supplied notes, preserved unchanged |
| `references/k-mean.fig` | Original MATLAB figure, preserved unchanged; open in MATLAB |

## Run it

### MATLAB

Open MATLAB in `matlab/` and run:

```matlab
run_kmeans_demo
```

The demo fixes the random seed so the generated sample is repeatable. `kmeans_clustering(X, K, maxIters, tol, seed)` accepts an `N`-by-`D` numeric matrix and returns one-based cluster IDs, a `K`-by-`D` centroid matrix, and diagnostics.

### Python

Python 3.9 or newer and NumPy are required. From `python/`:

```bash
python -m pip install numpy matplotlib
python run_kmeans_demo.py
```

`kmeans_clustering(X, n_clusters, max_iter, tol, random_state)` accepts rows as observations and columns as features. It returns zero-based cluster IDs, centroids, and an information dictionary. The demo uses Matplotlib only to draw the plot.

## Algorithm

1. Initialize `K` centroids by sampling distinct observations.
2. Compute squared Euclidean distances from every observation to every centroid.
3. Assign each observation to its nearest centroid.
4. Replace each centroid with the mean of the observations assigned to it.
5. Stop when the largest coordinate-wise centroid change is at most `tol`, or when `max_iter` is reached.

An empty cluster can occur, especially with duplicate observations or poor initialization. The supplied original script takes the mean of an empty set, which can produce `NaN` centroids. The maintained MATLAB and Python versions instead re-seed an empty cluster at a far-away observation and report convergence status.

## Important choices and limitations

- **Feature scale:** K-means uses Euclidean distance. Standardize features with different units or scales, and fit the scaler using training data only when evaluating downstream models.
- **Choosing `K`:** `K` is an input. Compare domain-informed candidates with inertia curves, silhouette scores, and stability across seeds; no single diagnostic proves the correct number of clusters.
- **Initialization:** different starts can reach different local minima. Repeat with several seeds or use a production library with `n_init` restarts for important analyses.
- **Geometry:** centroids and squared Euclidean distance favor compact, roughly spherical groups. K-means is sensitive to outliers and is a poor fit for strongly varying densities or non-convex groups.
- **Outliers:** extreme observations can pull centroids. Inspect them and consider robust alternatives where appropriate.
- **Evaluation:** if reference labels exist, use them only for post-hoc evaluation, not as K-means inputs. Cluster IDs may permute between runs.
- **Complexity:** a typical run costs approximately `O(N K D I)` for `I` iterations; memory use is approximately `O(NK + KD)` in these straightforward implementations.

## Reproducibility and validation

The demos use fixed seeds and generate the data in code, so no private dataset is required. Compare the results from several seeds, inspect cluster sizes and inertia, and check that each observation has one valid cluster ID. The MATLAB and Python random-number generators differ, so identical seeds do not produce identical points; compare the procedure and qualitative result rather than point-for-point output.

## References

- Lloyd, S. (1982). “Least squares quantization in PCM.” *IEEE Transactions on Information Theory*, 28(2), 129–137. DOI: [10.1109/TIT.1982.1056489](https://doi.org/10.1109/TIT.1982.1056489).
- MacQueen, J. (1967). “Some methods for classification and analysis of multivariate observations.” *Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and Probability*, 1, 281–297.
- scikit-learn user guide, [Clustering: K-means](https://scikit-learn.org/stable/modules/clustering.html#k-means).
