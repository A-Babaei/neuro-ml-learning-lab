# Support Vector Machines for Classification

This section introduces maximum-margin classification, shows library-based and from-scratch MATLAB/Python code, and surveys widely used SVM variants. The implemented from-scratch learner is a **linear binary soft-margin SVM** trained by batch subgradient descent. The library versions also support nonlinear kernels, multiclass classification, class weighting, and several specialized SVM estimators.

## Mathematical formulation

Given labeled examples $(x_i,y_i)$, where $x_i\in\mathbb{R}^d$ and $y_i\in\{-1,+1\}$, a linear decision boundary is $f(x)=w^\top x+b$. Predictions are $\hat y=\operatorname{sign}(f(x))$. The geometric margin is inversely proportional to $\|w\|_2$; maximizing it is equivalent to minimizing the weight norm.

### Hard-margin SVM

For perfectly separable training data:

$$
\min_{w,b}\;\frac12\|w\|_2^2 \quad\text{subject to}\quad y_i(w^\top x_i+b)\ge 1,\;i=1,\ldots,n. 
$$
### Soft-margin C-SVC

For nonseparable data, introduce slack $\xi_i\ge0$:

$$
\min_{w,b,\xi}\;\frac12\|w\|_2^2+C\sum_{i=1}^n\xi_i\quad\text{subject to}\quad y_i(w^\top x_i+b)\ge1-\xi_i. 
$$
Eliminating the slack gives hinge-loss minimization. This repository's from-scratch implementation minimizes the mean-loss form $\frac12\|w\|^2+C\,n^{-1}\sum_i\max(0,1-y_i(w^\top x_i+b))$. Its `C` convention follows that displayed objective; compare parameter scales carefully with software libraries whose objective normalizes loss differently.

The dual formulation is:

$
$$
\begin{aligned}
\max_{\alpha}\quad
& \sum_i\alpha_i-\frac12\sum_i\sum_j\alpha_i\alpha_jy_iy_jK(x_i,x_j)\\
\text{subject to}\quad
& 0\le\alpha_i\le C,\qquad \sum_i\alpha_i y_i=0.
\end{aligned}
$$
$
Only examples with nonzero dual coefficients are support vectors. For a kernel model, $f(x)=\sum_i\alpha_i y_iK(x_i,x)+b$. A kernel is valid when it is a positive-semidefinite similarity function; it corresponds to an inner product in an implicit feature space.

### Common kernels

| Kernel | Formula | Main parameters |
|---|---|---|
| Linear | $K(x,z)=x^\top z$ | `C` |
| Polynomial | $K(x,z)=(\gamma x^\top z+r)^p$ | degree $p$, $\gamma$, offset $r$, `C` |
| RBF / Gaussian | $K(x,z)=\exp(-\gamma\|x-z\|^2)$ | $\gamma$, `C` |
| Sigmoid | $K(x,z)=\tanh(\gamma x^\top z+r)$ | $\gamma$, $r$, `C`; not positive semidefinite for every setting |

Large `C` penalizes margin violations strongly and can fit training data more tightly. Large RBF `gamma` gives each example a narrower influence region. Tune them jointly using training-only cross-validation.

## Included approaches

| Path | Role | Notes |
|---|---|---|
| `matlab/svm_library.m` | MATLAB `fitcsvm` wrapper | Linear or kernel binary SVM; toolbox required |
| `matlab/linear_svm_from_scratch.m` | Complete linear hinge-loss objective and batch subgradient updates | No SVM toolbox; binary labels `-1,+1` |
| `matlab/svm_predict.m` | Decision scores and labels for the from-scratch model | Scores are signed distances up to scale |
| `python/svm_library.py` | scikit-learn `SVC`, `LinearSVC`, `NuSVC`, `OneClassSVM` helpers | Standard scaling can be included in a pipeline |
| `python/linear_svm_from_scratch.py` | Linear hinge-loss objective and complete batch subgradient updates | NumPy; binary labels `-1,+1` |
| `python/run_svm_demo.py` | Reproducible nonlinear and linear example | scikit-learn dataset and split |
| `matlab/run_svm_demo.m` | Reproducible MATLAB comparison | Synthetic binary data |

The from-scratch classifier is a linear SVM. Kernel expansion, SMO solvers, and multiclass decomposition are handled by the library implementation rather than hidden in the educational code. The subgradient method returns a practical linear separator but does not promise bit-for-bit or objective-equivalent parameters to `fitcsvm`/`SVC`.

## Run the examples

### Python

Install Python 3.9+ dependencies:

```bash
python -m pip install numpy scikit-learn
python run_svm_demo.py
```

```python
import numpy as np
from svm_library import fit_svm
from linear_svm_from_scratch import linear_svm_from_scratch, predict

X = np.array([[-2., -1.], [-1., -1.], [1., 1.], [2., 1.]])
y = np.array([-1., -1., 1., 1.])
model = fit_svm(X, y, kernel="linear", C=1.0, scale=True).fit(X, y)
print(model.predict(X))
manual = linear_svm_from_scratch(X, y, C=1.0)
print(predict(manual, X))
```

Wrapper functions return an unfitted scikit-learn estimator (or a preprocessing-plus-estimator pipeline); call `.fit(X_train, y_train)` before prediction. Avoid fitting preprocessing on validation/test observations: the pipeline learns scaling only from the training data during `.fit`.

### MATLAB

`svm_library` needs the Statistics and Machine Learning Toolbox. The from-scratch linear version needs base MATLAB.

```matlab
model = svm_library(Xtrain, ytrain, 'rbf', 1, 'auto', true);
[labels, scores] = predict(model, Xtest);
manual = linear_svm_from_scratch(Xtrain, ytrain, 1, 0.01, 2000, 42);
[manualLabels, decisionScores] = svm_predict(manual, Xtest);
```

`X` uses observations in rows in both languages. The function `predict` on MATLAB library models is MATLAB's built-in model method; `svm_predict` is specific to the educational linear learner.

## SVM kinds and useful modifications

| Variant | Use | MATLAB / Python pointers |
|---|---|---|
| C-SVC | Standard binary or multiclass classification | `fitcsvm` (binary); `SVC` (multiclass one-vs-one) |
| Linear SVM | High-dimensional sparse features or large sample counts | `fitclinear`; `LinearSVC` or `SGDClassifier(loss="hinge")` |
| Kernel SVM | Nonlinear decision boundaries | Gaussian/RBF, polynomial, or carefully selected custom kernel |
| Nu-SVC | Parameterize support-vector/error fraction via $\nu$ | `fitcsvm` options; `NuSVC` |
| One-class SVM | Novelty detection from representative normal data | `fitcsvm` one-class mode; `OneClassSVM` |
| Class-weighted SVM | Unequal class costs or imbalanced labels | class weights change per-class penalty $C_j$ |
| Sample-weighted SVM | Unequal example reliability/cost | per-sample weight modifies each example's penalty |
| Calibrated SVM | Probability estimates for decision support | calibrate on held-out/CV training predictions; raw margins are not probabilities |
| Approximate kernel SVM | Scale nonlinear models to larger datasets | Nyström or random Fourier features followed by linear SVM |

Useful optimization choices include training-only standardization, `LinearSVC`/linear solvers when a linear boundary is adequate, shrinking and cache sizing, support-vector reduction, and kernel approximation. These change compute or regularization behavior and must be checked on held-out data. A multiclass SVM is a construction from binary classifiers; report the actual decomposition and averaging used by the package.

## Evaluation and practical guidance

1. Split by participant/session/source where records are correlated; for biomedical signals, random epoch-level splitting can leak subject identity.
2. Fit scaling, feature selection, and kernel approximations only within each training fold. Use a pipeline in Python or fold-specific preprocessing in MATLAB.
3. Tune `C`, kernel, and kernel parameters using stratified cross-validation. Use nested CV or a final untouched test set for an unbiased performance estimate.
4. Report per-class precision/recall/F1, confusion matrix, balanced accuracy for imbalanced labels, and calibration when probabilities matter.
5. SVM scores are margins. An optional probability estimate requires calibration and can be less stable on small datasets.
6. Dense kernel SVC training can grow poorly with sample count; switch to linear or approximate-kernel methods when needed.
7. Scaling is important for distance-based kernels and linear penalties. The right scaling rule depends on the scientific meaning of features.

## References

- Cortes, C. and Vapnik, V. (1995). [Support-vector networks](https://doi.org/10.1007/BF00994018). *Machine Learning*, 20, 273–297.
- [scikit-learn SVM guide](https://scikit-learn.org/stable/modules/svm.html) and [SVC API](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html).
- MathWorks [`fitcsvm`](https://www.mathworks.com/help/stats/fitcsvm.html) and [linear classification with `fitclinear`](https://www.mathworks.com/help/stats/fitclinear.html).

