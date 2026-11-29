# Weighted K-nearest Neighbors (WKNN)

This section turns the supplied `wknn.m` course exercise into a reproducible, documented example with MATLAB and Python versions. The original file expects a `datatrain.mat` file that was not included with the supplied materials; the new demos generate their own labeled data and do not depend on that missing file.

## Idea

For each query observation, find its `k` closest training observations and let their labels vote. Weighted KNN gives closer neighbors more influence than distant ones. This is a lazy, non-parametric method: it stores training data and performs the distance calculations when predictions are requested.

For class `c`, a normalized score is:

`score(c | x) = sum_(i in N_k(x), y_i=c) w_i / sum_(i in N_k(x)) w_i`.

The predicted class is the class with the greatest score. The implementation supports inverse-distance and Gaussian-kernel weights.

## Contents

| Path | Purpose |
| --- | --- |
| `matlab/weighted_knn_classify.m` | MATLAB function for batch classification and distance-weighted scores |
| `matlab/run_weighted_knn_demo.m` | Self-contained synthetic example |
| `python/weighted_knn.py` | NumPy implementation with matching distance/weight options |
| `python/run_weighted_knn_demo.py` | Self-contained synthetic example |
| `references/wknn_original.m` | Supplied original script and functions, preserved unchanged |

## Run it

### MATLAB

Run `run_weighted_knn_demo` from the `matlab/` directory. The function takes training observations as rows (`N`-by-`D`), one label per row, and query observations as rows. For example:

```matlab
[predicted, scores, classes, neighbors] = weighted_knn_classify( ...
    Xtrain, ytrain, Xtest, 15, 'euclidean', 'inverse', 1, 5);
```

### Python

Python 3.9 or newer and NumPy are required. Matplotlib is only needed for the demo plot.

```bash
python -m pip install numpy matplotlib
python run_weighted_knn_demo.py
```

```python
from weighted_knn import weighted_knn_classify

predicted, scores, classes, neighbors = weighted_knn_classify(
    X_train, y_train, X_test, k=15,
    metric="euclidean", weighting="inverse", sigma=1.0, minkowski_p=5.0
)
```

The Python function returns class predictions, normalized class scores, sorted class labels, and the indices of the selected training neighbors.

## Distances and weights

Supported distance metrics are Euclidean, Manhattan (city-block), Chebyshev, Minkowski, cosine, and correlation distance. Minkowski defaults to `p=5`, matching the original script. Distances depend on feature scales: standardize numeric features when appropriate, fitting the transformation on the training partition only.

- **Inverse distance:** `w_i = 1 / d_i` for nonzero distances. If one or more selected neighbors exactly match a query, only those exact matches vote, equally; this avoids division by zero and prevents arbitrary nearby points from dominating exact copies.
- **Gaussian kernel:** `w_i = exp(-0.5 * (d_i / sigma)^2)`, where `sigma` must be positive and should be selected with validation data.
- Scores are normalized to sum to one for each query. Exact score ties are resolved deterministically by the sorted class order.

The original file contains two weighting approaches: a Gaussian-like demonstration expression and an inverse-distance classifier. Its demonstration expression does not use the standard Gaussian bandwidth formula. This rewrite uses the conventional Gaussian kernel above and documents the choice.

## Parameters and evaluation

- `k` must be between 1 and the number of training observations. Tune it with cross-validation; an odd number does not eliminate ties for multiclass tasks.
- Select the distance and weighting rule using validation data. Cosine and correlation distance have special behavior when vectors have zero norm or zero variance; this implementation treats undefined comparisons as maximally distant.
- Use stratified splits when classes are imbalanced. Report class-wise metrics, a confusion matrix, and the selected validation procedure.
- Avoid data leakage: feature scaling, feature selection, and parameter selection must not use the held-out test set.
- Neighbor voting can be sensitive to irrelevant features and local label noise. KNN also needs to retain training observations; prediction work grows with the training set unless a search index is used.
- The demo's plotted query and training points are illustrative only; they are not biomedical measurements or a performance benchmark.

## How this relates to the supplied MATLAB file

The original `wknn.m` stores training features as columns (`D`-by-`N`) and uses `load datatrain`, but the referenced MAT file was not supplied. The maintained versions use the more common rows-as-observations convention and provide a generated demonstration dataset. The original custom classifier branches for Euclidean, city-block, Chebyshev, Minkowski, cosine, and correlation metrics are preserved for study in `references/wknn_original.m`.

## References

- Cover, T. M., and Hart, P. E. (1967). “Nearest neighbor pattern classification.” *IEEE Transactions on Information Theory*, 13(1), 21–27. DOI: [10.1109/TIT.1967.1053964](https://doi.org/10.1109/TIT.1967.1053964).
- Dudani, S. A. (1976). “The distance-weighted k-nearest-neighbor rule.” *IEEE Transactions on Systems, Man, and Cybernetics*, SMC-6(4), 325–327. DOI: [10.1109/TSMC.1976.5408784](https://doi.org/10.1109/TSMC.1976.5408784).
- scikit-learn user guide, [Nearest Neighbors](https://scikit-learn.org/stable/modules/neighbors.html).
