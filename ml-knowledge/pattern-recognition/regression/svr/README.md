# Support Vector Regression

This topic covers epsilon-support vector regression (epsilon-SVR), using the supplied university MATLAB example as a starting point. It provides MATLAB and Python library wrappers and explicit dual-formulation implementations. The from-scratch Python code delegates the generic constrained optimization to SciPy SLSQP; the MATLAB version delegates it to `quadprog` (Optimization Toolbox). Both expose the kernel matrix, constraints, coefficients, intercept estimation, and prediction equation.

## Mathematical formulation

For observations $(x_i,y_i)$, epsilon-SVR fits $f(x)=w^\top\phi(x)+b$ while ignoring residuals within an $\epsilon$-wide tube. The two nonnegative slack variables $\xi_i^+$ and $\xi_i^-$ measure violations on opposite sides of the tube.

The primal optimization problem is:

$$
\min_{w,b,\xi^+,\xi^-}
\quad \frac{1}{2}\|w\|_2^2+C\sum_{i=1}^{n}(\xi_i^++\xi_i^-)
$$

subject to

$$
\begin{aligned}
y_i-f(x_i)&\le \epsilon+\xi_i^+,\\
f(x_i)-y_i&\le \epsilon+\xi_i^-,\\
\xi_i^+,\xi_i^-&\ge0.
\end{aligned}
$$

The corresponding epsilon-insensitive loss is

$$
L_\epsilon(y,f)=\max\left(0,\lvert y-f\rvert-\epsilon\right).
$$

Let $\alpha_i^+$ and $\alpha_i^-$ be the dual coefficients for the upper and lower tube constraints. With kernel matrix $K_{ij}=K(x_i,x_j)$, the dual problem is:

$$
\begin{aligned}
\max_{\alpha^+,\alpha^-}\quad
&-\frac{1}{2}(\alpha^+-\alpha^-)^\top K(\alpha^+-\alpha^-)\\
&-\epsilon\mathbf{1}^\top(\alpha^++\alpha^-)\\
&+y^\top(\alpha^+-\alpha^-)\\
\text{subject to}\quad
&\mathbf{1}^\top(\alpha^+-\alpha^-)=0,\\
&0\le\alpha_i^+,\alpha_i^-\le C.
\end{aligned}
$$

Prediction uses the kernel expansion

$$
f(x)=\sum_{i=1}^{n}(\alpha_i^+-\alpha_i^-)K(x_i,x)+b.
$$

For a free support vector, $0<\alpha_i^+<C$ gives
$b=y_i-\epsilon-\sum_j(\alpha_j^+-\alpha_j^-)K(x_j,x_i)$;
$0<\alpha_i^-<C$ gives
$b=y_i+\epsilon-\sum_j(\alpha_j^+-\alpha_j^-)K(x_j,x_i)$.
Implementations average valid free-support-vector intercept estimates. $C$ controls regularization, while $\epsilon$ sets tube width and model sparsity.

The provided original MATLAB training script solves the same dual quadratic program with `quadprog`. Its predictor then evaluates the kernel expansion. The maintained from-scratch version recomputes bias from free support vectors; the original source is preserved unchanged for comparison.

## Kernels

| Kernel | Formula | Parameter meaning |
|---|---|---|
| Linear | $x^\top z$ | linear function in original feature space |
| RBF | $\exp(-\gamma\|x-z\|^2)$ | `gamma` sets locality; MATLAB wrapper may express this as a length scale |
| Polynomial | $(\gamma x^\top z+r)^p$ | degree and offset govern interactions |

This repository's Python scratch implementation uses $\gamma=1/d$ by default for RBF/poly. Its MATLAB implementation uses an RBF width $\sigma$, $\exp(-\|x-z\|^2/(2\sigma^2))$, matching the supplied course kernel, and the polynomial form $(x^\top z+1)^p$. Library defaults differ; set parameters explicitly for controlled comparisons.

## Contents

| Path | Contents |
|---|---|
| `matlab/svr_library.m` | MATLAB `fitrsvm` wrapper |
| `matlab/svr_from_scratch.m` | epsilon-SVR dual and QP call to `quadprog` |
| `matlab/svr_predict.m` | Kernel expansion prediction |
| `python/svr_library.py` | scikit-learn `SVR` and `NuSVR` wrappers |
| `python/svr_from_scratch.py` | epsilon-SVR dual solved using SciPy SLSQP |
| `python/run_svr_demo.py` | Compares library and explicit dual model on a reproducible curve |
| `references/` | Original `.m`, `.fig`, and `.docx` university materials, retained unchanged |
| `assets/` | Supplied dataset and prediction plots |

### Python example

Requires Python 3.9+, NumPy, SciPy, and scikit-learn.

```bash
python -m pip install numpy scipy scikit-learn
python run_svr_demo.py
```

```python
from svr_library import fit_svr
from svr_from_scratch import svr_from_scratch, predict

library_model = fit_svr(X_train, y_train, kernel="rbf", C=10,
                        epsilon=0.08, gamma=0.35, scale=True)
library_model.fit(X_train, y_train)
y_library = library_model.predict(X_test)

manual_model = svr_from_scratch(X_train, y_train, kernel="rbf", C=10,
                                epsilon=0.08, gamma=0.35)
y_manual = predict(manual_model, X_test)
```

`fit_svr` returns an unfitted estimator or a standardization pipeline. Scaling the target may also help when outputs have very large/small magnitude; fit any target transform using training data only and invert it for predictions.

### MATLAB example

`svr_library` requires Statistics and Machine Learning Toolbox. `svr_from_scratch` requires Optimization Toolbox (`quadprog`).

```matlab
libraryModel = svr_library(Xtrain, ytrain, 'gaussian', 10, 0.08, 'auto', true);
yLibrary = predict(libraryModel, Xtest);

manualModel = svr_from_scratch(Xtrain, ytrain, 'rbf', 1.2, 10, 0.08);
yManual = svr_predict(manualModel, Xtest);
```

The maintained MATLAB functions use observations in rows, unlike the supplied original course functions, which expect observations in columns. The preserved originals are not silently modified; check their comments and call convention before running them.

## SVR variants and related modifications

| Method | Objective / role | Available here |
|---|---|---|
| Epsilon-SVR | Epsilon-insensitive loss; support vectors lie on/outside the epsilon tube | Library and explicit dual, MATLAB/Python |
| Nu-SVR | Uses $\nu$ to control tube/support-vector behavior | Python library helper; MATLAB via `fitrsvm` options |
| Linear SVR | Scalable linear regression, especially with many features | Library: `LinearSVR` / MATLAB `fitrlinear` can be added for high-dimensional data |
| Weighted SVR | Per-sample costs for heteroscedastic or unequal-reliability observations | Use sample weights in supported library estimators; not in scratch solver |
| Robust alternatives | Huber, quantile, or asymmetric losses when epsilon loss is unsuitable | Compare with non-SVM regressors; not equivalent to epsilon-SVR |
| Kernel approximation | Nyström/random Fourier mappings followed by linear regression | Useful when the full kernel matrix is too expensive |

Treat “optimized SVR” as a measured design choice: standardize features, tune `C`, epsilon and kernel settings within CV, use `LinearSVR` for large linear problems, and use approximate features or a smaller representative set for large nonlinear data. Avoid claiming better generalization solely from faster training.

## Validation and interpretation

- Keep test observations outside hyperparameter selection. For repeated measures, split by participant/session, not random rows.
- Compare MAE and RMSE; inspect residual plots and error by target range. Report the epsilon width and target units.
- Use training-only scaling. The RBF distance is highly scale-sensitive.
- Kernel methods store training examples and can require quadratic memory for the kernel matrix. For large data, consider a linear or approximate method.
- The provided course plots show a noisy one-dimensional curve; they are illustrative, not an independent test evaluation.
- Solver outcomes can depend on tolerances and conditioning. Check the optimizer status and predictions before use.

## Supplied figures

![Supplied SVR dataset plot](assets/SVR_dataset.jpg)

![Supplied SVR prediction plot](assets/SVR_prediction.jpg)

## References

- Smola, A. J. and Schölkopf, B. (2004). [A tutorial on support vector regression](https://doi.org/10.1023/B:STCO.0000035301.49549.88). *Statistics and Computing*, 14, 199–222.
- [scikit-learn SVM guide](https://scikit-learn.org/stable/modules/svm.html), including `SVR` and `NuSVR`.
- MathWorks [`fitrsvm`](https://www.mathworks.com/help/stats/fitrsvm.html) documentation.
- Course materials by A. Babaei (2024), preserved under `references/` with the submitted plots under `assets/`.

