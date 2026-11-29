# K-nearest Neighbors: KNN, WKNN, and DWKNN

This project covers the three KNN variants requested for the Pattern Recognition knowledge base: unweighted K-nearest neighbors (KNN), inverse-distance weighted KNN (WKNN), and Dudani's linear distance-weighted KNN (DWKNN). For each method, there are two code versions in both languages: the existing shared configurable function and a separate, complete standalone function. It also includes mathematical formulations, comparison demos, evaluation guidance, and the original course script.

## Terminology used here

The literature does not use **WKNN** and **DWKNN** consistently: distance-weighted KNN is itself often called weighted KNN. To make the three implementations distinct and reproducible, this repository uses:

1. **KNN:** uniform, unweighted majority vote.
2. **WKNN:** inverse-distance voting, matching the inverse-distance classifier in the supplied `wknn.m`.
3. **DWKNN:** Dudani's linear distance weighting, where the closest selected neighbor receives the greatest weight and the farthest selected neighbor receives zero (unless all selected distances tie).

The shared implementation also supports a Gaussian-kernel weighting option as another WKNN choice. In the code, select the method by setting `weighting` to `"uniform"`, `"inverse"`, `"dudani"`, or `"gaussian"` (MATLAB accepts the matching character-vector values).

## Mathematical formulation

Let the labeled training set be $T = \{(x_i, y_i)\}_{i=1}^{n}$, with feature vectors $x_i$ and class labels $y_i$. For a query $x$, choose a distance function $d(x, x_i)$. Sort the observations by increasing distance and denote the selected $k$ neighbors by $(x_{(1)}, y_{(1)}), \ldots, (x_{(k)}, y_{(k)})$, with distances $d_{(1)} \leq \cdots \leq d_{(k)}$. Let $\mathbb{1}[y_{(r)}=c]$ equal 1 when neighbor $r$ has class $c$, and 0 otherwise.

All three variants compute class evidence $S_c(x)$ and predict the class with the largest evidence:

$$
\hat{y}(x) = \underset{c}{\operatorname{argmax}}\; S_c(x).
$$

| Variant | Neighbor weight | Class evidence | Code option |
| --- | --- | --- | --- |
| KNN | $w_r = 1$ | $S_c(x) = \sum_{r=1}^{k} \mathbb{1}[y_{(r)}=c]$ | `uniform` |
| WKNN (inverse distance) | $w_r = 1 / d_{(r)}$ | $S_c(x) = \sum_{r=1}^{k} w_r \mathbb{1}[y_{(r)}=c]$ | `inverse` |
| DWKNN (Dudani linear) | $w_r = (d_{(k)}-d_{(r)}) / (d_{(k)}-d_{(1)})$ | $S_c(x) = \sum_{r=1}^{k} w_r \mathbb{1}[y_{(r)}=c]$ | `dudani` |

For WKNN and DWKNN, this implementation normalizes weights by their sum before computing scores. Normalization does not change the winning class but makes scores easier to compare. The resulting score is a voting share, not automatically a calibrated probability.

### KNN: uniform majority vote

Every selected neighbor contributes one vote, regardless of distance:

$$w_r = 1,$$

$$S_c(x) = \sum_{r=1}^{k} \mathbb{1}[y_{(r)}=c].$$

This is the simplest baseline and is equivalent to inverse-distance weighting with equal distances only in some special cases. If classes tie, the implementation resolves the tie deterministically using the sorted class order; choose a different rule if your application requires one.

### WKNN: inverse-distance weighting

Closer neighbors contribute more evidence by an inverse-distance rule:

$$w_r = \frac{1}{d_{(r)}} \qquad \text{for } d_{(r)}>0.$$

If a query exactly matches one or more selected training observations (`d_(r)=0`), only the exact matches vote, equally. This avoids division by zero and prevents non-matching points from outweighing exact duplicates. The normalized class score is:

$$S_c(x) = \frac{\sum_{r=1}^{k} w_r\,\mathbb{1}[y_{(r)}=c]}{\sum_{r=1}^{k} w_r}.$$

The name WKNN can also refer broadly to any weighted neighbor vote. The optional Gaussian rule is $w_r = \exp\!\left(-\tfrac{1}{2}(d_{(r)}/\sigma)^2\right)$, where $\sigma > 0$ controls how quickly influence falls with distance. Select $\sigma$ on validation data.

### DWKNN: Dudani linear distance weighting

Dudani's linear weighting maps the nearest selected neighbor to weight 1 and the farthest selected neighbor to weight 0:

$$w_r = \frac{d_{(k)} - d_{(r)}}{d_{(k)} - d_{(1)}} \qquad \text{when } d_{(k)} > d_{(1)}.$$

When all selected neighbors have the same distance (`d_(k) = d_(1)`), the implementation falls back to uniform weights. It then normalizes the weights by `sum_r w_r` and uses the same class-evidence equation above. This is the linear-voting form of the distance-weighted rule associated with Dudani (1976). The original paper title calls it the distance-weighted K-nearest-neighbor rule; some sources abbreviate this family as WKNN, which is why this README states its convention explicitly.

## Contents

| Path | Purpose |
| --- | --- |
| `matlab/weighted_knn_classify.m` | **Version 1:** shared MATLAB function supporting uniform, inverse, Gaussian, and Dudani votes |
| `matlab/knn_classify.m` | **Version 2:** complete, standalone uniform-vote KNN function |
| `matlab/wknn_classify.m` | **Version 2:** complete, standalone inverse-distance WKNN function |
| `matlab/dwknn_classify.m` | **Version 2:** complete, standalone Dudani DWKNN function |
| `matlab/run_weighted_knn_demo.m` | Generated comparison using the three standalone MATLAB functions |
| `python/weighted_knn.py` | **Version 1:** NumPy classifier supporting the same vote options and named convenience wrappers |
| `python/knn.py` | **Version 2:** complete, standalone uniform-vote KNN function |
| `python/wknn.py` | **Version 2:** complete, standalone inverse-distance WKNN function |
| `python/dwknn.py` | **Version 2:** complete, standalone Dudani DWKNN function |
| `python/run_weighted_knn_demo.py` | Generated comparison using the three standalone Python functions |
| `references/wknn_original.m` | Supplied original MATLAB source, preserved unchanged |

The source script loads a `datatrain.mat` file that was not included with the materials. The maintained demos generate labeled points themselves and therefore do not require that missing file.

## Run it

### MATLAB

Run `run_weighted_knn_demo` from the `matlab/` directory. **Version 1**, the shared function, expects rows to be observations and columns to be features:

```matlab
[pred, scores, classes, neighbors] = weighted_knn_classify( ...
    Xtrain, ytrain, Xtest, 15, 'euclidean', 'dudani', 1, 5);
```

Change `'dudani'` to `'uniform'` for KNN or `'inverse'` for WKNN. Use `'gaussian'` for the optional Gaussian-weighted version. The inputs are `Xtrain` (`N`-by-`D`), `ytrain` (`N` labels), and `Xtest` (`M`-by-`D`). Outputs are predicted labels, normalized class scores (`M`-by-`number of classes`), sorted class labels, and selected training-row indices.

**Version 2** has a complete function for each method. Each function includes the distance calculations and voting logic in its own `.m` file:

```matlab
knn_classify(Xtrain, ytrain, Xtest, 15, 'euclidean', 5)
wknn_classify(Xtrain, ytrain, Xtest, 15, 'euclidean', 5)
dwknn_classify(Xtrain, ytrain, Xtest, 15, 'euclidean', 5)
```

### Python

Python 3.9 or newer and NumPy are required; Matplotlib is used by the demo only. The demo imports each standalone method from its own file. For **Version 1**, call the shared configurable function:

```bash
python -m pip install numpy matplotlib
python run_weighted_knn_demo.py
```

```python
from weighted_knn import weighted_knn_classify

pred, scores, classes, neighbors = weighted_knn_classify(
    X_train, y_train, X_test, k=15,
    metric="euclidean", weighting="dudani"
)
```

**Version 2** provides one complete function per method in `knn.py`, `wknn.py`, and `dwknn.py`. Each contains its own distance calculations, neighbor selection, vote calculation, and validation; none forwards to `weighted_knn.py`:

```python
from knn import knn_classify
from wknn import wknn_classify
from dwknn import dwknn_classify

knn_result = knn_classify(X_train, y_train, X_test, k=15)
wknn_result = wknn_classify(X_train, y_train, X_test, k=15)
dwknn_result = dwknn_classify(X_train, y_train, X_test, k=15)
```

Each standalone function returns predictions, normalized class scores, sorted class labels, and selected training-row indices.

## Distance metrics, feature scales, and parameters

Both implementations support Euclidean, Manhattan (city-block), Chebyshev, Minkowski, cosine, and correlation distance. Minkowski defaults to `p=5`, as in the source file. Distances depend on feature scale: standardize features with different units or ranges, fitting the scaler on training data only.

- `k` must be from 1 through the number of training rows. Select it using cross-validation or a validation partition.
- Select the distance metric, weighting method, and Gaussian `sigma` using training/validation data. Do not tune against the held-out test set.
- The implementations sort neighbors deterministically; ties in distance preserve training-row order. Class ties use sorted class order.
- Cosine distance is undefined for zero-norm vectors and correlation distance is undefined for zero-variance vectors. These implementations assign such comparisons neutral distance 1 (zero similarity).
- Use stratified validation for imbalanced classes and report class-level precision/recall, confusion matrices, and uncertainty as appropriate.

## Assumptions and limitations

KNN assumes that the selected distance meaningfully captures similarity for the task. Irrelevant or differently scaled features can dominate the neighborhood. `k` too small is sensitive to noise; `k` too large can blur local boundaries. Weighted methods reduce the influence of farther selected neighbors, but they do not fix a poor distance metric, a poor feature representation, or class imbalance by themselves.

Prediction in this straightforward implementation computes distances from each query to the training set, costing roughly `O(M N D)` for `M` queries, `N` training observations, and `D` features, plus neighbor sorting. Storage is `O(ND)`. Tree or approximate-neighbor indexes may help for suitable metrics and data dimensions, though high-dimensional data can make neighborhoods less informative.

The generated demo is for understanding the voting rules; it is not a biomedical dataset or a model-performance claim. For physiological recordings, prevent patient/session leakage between train and test partitions and document preprocessing and data provenance.

## Notes about the supplied file

The original `wknn.m` stores observations as columns (`D`-by-`N`) and uses `load datatrain`. The maintained versions use rows as observations, include the six distance families present in the source, and add validation and reproducible demos. The original script's `mywknnclassify5` normalizes neighbor distances by the `(k+1)`-th distance, then uses inverse-distance votes; this positive common scaling does not affect the normalized inverse-distance vote except for numerical safeguards. Its initial Gaussian-like demonstration expression is not the conventional Gaussian kernel, so the maintained Gaussian option uses the standard bandwidth form stated above.

## References

- Cover, T. M., and Hart, P. E. (1967). “Nearest neighbor pattern classification.” *IEEE Transactions on Information Theory*, 13(1), 21–27. [DOI: 10.1109/TIT.1967.1053964](https://doi.org/10.1109/TIT.1967.1053964).
- Dudani, S. A. (1976). “The distance-weighted k-nearest-neighbor rule.” *IEEE Transactions on Systems, Man, and Cybernetics*, SMC-6(4), 325–327. [DOI: 10.1109/TSMC.1976.5408784](https://doi.org/10.1109/TSMC.1976.5408784).
- scikit-learn user guide, [Nearest Neighbors](https://scikit-learn.org/stable/modules/neighbors.html).
