# K-means Clustering

This project teaches **K-means clustering** in two complementary ways, in MATLAB and Python:

1. **Use the established library function**: MATLAB `kmeans` or scikit-learn `KMeans`, with K-means++ initialization and repeated starts.
2. **Study a complete implementation**: a self-contained Lloyd algorithm written from scratch. It includes initialization, distance calculations, assignment, centroid updates, empty-cluster handling, stopping, and diagnostics.

It also preserves the supplied university materials and includes reproducible examples.

## Mathematical formulation

Let the dataset be \(X=\{x_1,\ldots,x_N\}\), with \(x_i\in\mathbb{R}^D\), and choose \(K\) clusters. K-means jointly selects centroids \(\mu_1,\ldots,\mu_K\) and assignments \(z_i\in\{1,\ldots,K\}\) to minimize the within-cluster sum of squared errors (also called inertia):

$$
\min_{\mu_1,\ldots,\mu_K,\;z_1,\ldots,z_N}
J = \sum_{i=1}^{N}\left\|x_i-\mu_{z_i}\right\|_2^2.
$$

Equivalently, using binary membership indicators \(r_{ik}\in\{0,1\}\), where \(r_{ik}=1\) means observation \(i\) belongs to cluster \(k\):

$$
J = \sum_{i=1}^{N}\sum_{k=1}^{K} r_{ik}\left\|x_i-\mu_k\right\|_2^2,
\qquad \sum_{k=1}^{K}r_{ik}=1.
$$

The exact joint optimization is combinatorial. Lloyd's algorithm alternates two easier minimizations:

**1. Assignment step.** With centroids fixed, assign each observation to its closest centroid:

$$
z_i^{(t+1)}=\arg\min_{k\in\{1,\ldots,K\}}\left\|x_i-\mu_k^{(t)}\right\|_2^2.
$$

**2. Update step.** With assignments fixed, minimize the objective with respect to each centroid. For cluster \(C_k=\{i:z_i=k\}\), set the derivative of the squared-error sum to zero:

$$
\frac{\partial}{\partial\mu_k}\sum_{i\in C_k}\|x_i-\mu_k\|_2^2
=2\sum_{i\in C_k}(\mu_k-x_i)=0
\quad\Longrightarrow\quad
\mu_k^{(t+1)}=\frac{1}{|C_k|}\sum_{i\in C_k}x_i.
$$

Each assignment/update step does not increase inertia. The algorithm stops when centroid movement is small, labels no longer change, or the iteration limit is reached. It converges to a local optimum, not necessarily the global optimum. Empty clusters have no mean; this repository's from-scratch functions re-seed them at a poorly represented observation.

### K-means++ initialization

The library versions use K-means++ initialization. Choose the first center from the observations, then choose each later center with probability proportional to its squared distance from the nearest already chosen center:

$$
\Pr(x_i\text{ is next})=\frac{D(x_i)^2}{\sum_j D(x_j)^2},
\qquad D(x_i)=\min_{\mu\in M}\|x_i-\mu\|_2.
$$

This spreads initial centers and often improves results. Multiple independent starts are still useful because K-means can reach different local minima.

## Contents

| Path | Purpose |
| --- | --- |
| `matlab/kmeans_library.m` | MATLAB Statistics and Machine Learning Toolbox `kmeans` wrapper; K-means++ and multiple replicates |
| `matlab/kmeans_clustering.m` | Complete Lloyd K-means implementation, written from scratch; no toolbox needed |
| `matlab/run_kmeans_demo.m` | Reproducible example and plot comparing library and from-scratch approaches |
| `python/kmeans_library.py` | scikit-learn `KMeans` wrapper; K-means++ and multiple restarts |
| `python/kmeans_clustering.py` | Complete Lloyd K-means implementation, written from scratch; NumPy only |
| `python/run_kmeans_demo.py` | Reproducible example and plot comparing both approaches |
| `assets/k-means-result.png` | Supplied rendered result |
| `references/K_Mean_original.m` | Original supplied MATLAB script, preserved unchanged |
| `references/K-mean.docx` | Original supplied notes |
| `references/k-mean.fig` | Original MATLAB figure; open it in MATLAB |

## Run it

### MATLAB library version

Requires the Statistics and Machine Learning Toolbox. From the `matlab/` directory:

```matlab
[labels, centers, info] = kmeans_library(X, 3, 300, 10, 42);
```

The wrapper calls MATLAB's built-in `kmeans` with K-means++ initialization and 10 replicates. Labels are one-based. MATLAB's function returns inertia and cluster sizes through the wrapper; it does not expose the selected replicate's iteration count or convergence flag through this interface.

### MATLAB from-scratch version

No toolbox required. The same input/output convention applies:

```matlab
[labels, centers, info] = kmeans_clustering(X, 3, 300, 1e-6, 42);
```

This implementation uses distinct data points for random initialization and re-seeds empty clusters. It returns iteration count, convergence status, inertia, and cluster sizes.

### Python library version

Requires Python 3.9+, NumPy, and scikit-learn. Matplotlib is needed only for the plot:

```bash
python -m pip install numpy scikit-learn matplotlib
python run_kmeans_demo.py
```

Use the wrapper from `python/` like this:

```python
from kmeans_library import kmeans_library
labels, centers, info = kmeans_library(X, n_clusters=3, n_init=10, random_state=42)
```

Labels are zero-based. The wrapper returns scikit-learn's selected model inertia, iteration count, and cluster sizes. The from-scratch implementation also reports its own stopping status.

### Python from-scratch version

Only NumPy is needed for the function itself:

```python
from kmeans_clustering import kmeans_clustering
labels, centers, info = kmeans_clustering(X, n_clusters=3, random_state=42)
```

This complete Lloyd implementation returns zero-based labels, centroids, iterations, convergence status, inertia, and cluster sizes.

## Supplied example

The original script generates three 2-D Gaussian clouds with 100 observations near each of \([2,2]\), \([-2,-2]\), and \([2,-2]\), and requests \(K=3\). The demos create data in code and compare the library and hand-written implementations on the same observations. Numeric cluster IDs and plot colors are arbitrary and can permute between implementations.

![Supplied K-means clustering result](assets/k-means-result.png)

## Important choices and limitations

- **Feature scales:** Euclidean distance gives larger-scale features more influence. Standardize features measured in different units. Fit transformations only on training data when preparing inputs for downstream evaluation.
- **Choosing \(K\):** compare domain-informed candidates using inertia curves, silhouette scores, and stability across seeds. These diagnostics inform rather than prove the correct cluster count.
- **Local minima:** use several initializations and compare inertia. The library wrappers default to 10 K-means++ starts; tune the count for the problem.
- **Cluster geometry:** the squared Euclidean objective favors compact, roughly spherical clusters. K-means can perform poorly for non-convex shapes, widely varying densities, or strong outliers.
- **Labels:** cluster IDs are arbitrary. If known labels exist, use them only for post-hoc evaluation rather than as K-means inputs.
- **Complexity:** a straightforward Lloyd iteration costs approximately \(O(NKD)\); across \(I\) iterations this is \(O(NKDI)\). The distance matrix requires \(O(NK)\) memory.
- **Randomness:** MATLAB and NumPy use different random generators; the same seed does not yield identical data or initial centers. Compare algorithm behavior and inertia, not the exact label numbers.

## References

- Lloyd, S. (1982). “Least squares quantization in PCM.” *IEEE Transactions on Information Theory*, 28(2), 129–137. [DOI: 10.1109/TIT.1982.1056489](https://doi.org/10.1109/TIT.1982.1056489).
- MacQueen, J. (1967). “Some methods for classification and analysis of multivariate observations.” *Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and Probability*, 1, 281–297.
- Arthur, D., and Vassilvitskii, S. (2007). “k-means++: The advantages of careful seeding.” *Proceedings of the 18th Annual ACM-SIAM Symposium on Discrete Algorithms*, 1027–1035. [Paper](https://theory.stanford.edu/~sergei/papers/kMeansPP-soda.pdf).
- MATLAB documentation, [`kmeans`](https://www.mathworks.com/help/stats/kmeans.html).
- scikit-learn documentation, [`sklearn.cluster.KMeans`](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html).

