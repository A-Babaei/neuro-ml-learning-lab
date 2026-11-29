# Naive Bayes and Bayesian Classification

This section collects Bayesian classifiers, with library and from-scratch examples in Python and MATLAB. It covers the Naive Bayes family, practical variants, optimization, evaluation, and the university material supplied with this repository.

> **Terminology note about the supplied MATLAB example:** `NaveBayes.m` estimates a full covariance matrix per class and evaluates a multivariate Gaussian density. That is a Gaussian Bayes classifier with quadratic boundaries (QDA in the nonsingular case), not Naive Bayes, because it does not assume conditional independence of features. The source is preserved as a historical reference; a true diagonal-covariance Gaussian Naive Bayes implementation is included separately.

## Contents

- [`python/`](python/): a scikit-learn estimator factory and transparent implementations of Gaussian, Multinomial, Bernoulli, and categorical Naive Bayes; reproducible demos.
- [`matlab/`](matlab/): MATLAB `fitcnb` example, Gaussian Naive Bayes from scratch, and full-covariance Gaussian Bayes reference implementation.
- [`assets/`](assets/): supplied course images and generated comparison figures.
- [`references/`](references/): original scripts, Word notes, and MATLAB figure.

## Bayes rule

For classes $C_k$, feature vector $x$, prior $\pi_k=P(C_k)$, likelihood $p(x\mid C_k)$, and evidence $p(x)$, Bayes' rule gives:

$$
P(C_k\mid x)=\frac{p(x\mid C_k)\,\pi_k}{\sum_{j=1}^{K}p(x\mid C_j)\,\pi_j}.
$$

The denominator is common to all classes, so maximum a posteriori (MAP) classification is

$$
\hat y=\arg\max_k\left[\log\pi_k+\log p(x\mid C_k)\right].
$$

Log scores avoid underflow when multiplying many small probabilities. Priors can be empirical, uniform, or supplied by the application.

## Naive conditional-independence assumption

Naive Bayes assumes features are independent **conditional on the class**:

$$
p(x\mid C_k)=\prod_{j=1}^{d}p(x_j\mid C_k),\qquad
\hat y=\arg\max_k\left[\log\pi_k+\sum_{j=1}^{d}\log p(x_j\mid C_k)\right].
$$

This assumption makes estimation simple and often effective for high-dimensional sparse data. It is an approximation; correlated features can make posterior probabilities poorly calibrated even when classification accuracy is useful.

## Main variants and likelihoods

### Gaussian Naive Bayes

For continuous feature $j$, class $k$ has mean $\mu_{kj}$ and variance $\sigma^2_{kj}$:

$$
p(x_j\mid C_k)=\frac{1}{\sqrt{2\pi\sigma^2_{kj}}}
\exp\!\left[-\frac{(x_j-\mu_{kj})^2}{2\sigma^2_{kj}}\right].
$$

Estimate means and variances per class-feature pair. A variance floor or smoothing parameter prevents near-zero variance from dominating scores. Use for continuous features whose within-class marginal distributions are roughly bell-shaped.

### Multinomial Naive Bayes

For nonnegative count features, let $x_j$ be a feature count, $N_{kj}$ the count of feature $j$ in class $k$, and $\alpha\geq0$ the additive-smoothing constant:

$$
\theta_{kj}=\frac{N_{kj}+\alpha}{\sum_j N_{kj}+\alpha d},\qquad
\log p(x\mid C_k)=\sum_j x_j\log\theta_{kj}+\text{constant}.
$$

Common for bag-of-words and event counts. `ComplementNB` estimates each class from the complement of that class and can improve imbalanced text classification.

### Bernoulli Naive Bayes

For binary indicators $x_j\in\{0,1\}$, the class-conditional log likelihood is

$$
\log p(x\mid C_k)=\sum_j\left[x_j\log\theta_{kj}+(1-x_j)\log(1-\theta_{kj})\right].
$$

Unlike Multinomial NB, absent features contribute evidence. Smoothing keeps probabilities away from zero and one.

### Categorical Naive Bayes

For discrete feature values (x_j\in\{1,\ldots,V_j\}\), estimate a smoothed class-conditional probability table for each feature. This is appropriate when categories are labels rather than numeric magnitudes; do not encode categories as arbitrary real numbers and use Gaussian NB.

### Gaussian Bayes with full covariance (QDA)

The supplied code models a joint multivariate Gaussian per class:

$$
\log p(x\mid C_k)=-\tfrac12\left[d\log(2\pi)+\log|\Sigma_k|+(x-\mu_k)^T\Sigma_k^{-1}(x-\mu_k)\right].
$$

This allows within-class feature correlations, but estimates \(d(d+1)/2\) covariance terms per class, needs more data, and can be unstable when covariance is singular. A diagonal covariance gives Gaussian NB. Shrinkage or regularization can stabilize the full-covariance model.

## Variants, modifications, and optimization

| Variant | Key idea | When to consider it |
|---|---|---|
| Gaussian NB | Independent Gaussian marginals | Continuous features |
| Multinomial NB | Count likelihood | Text/event counts |
| Bernoulli NB | Binary presence/absence | Binary or binarized features |
| Categorical NB | Per-feature category tables | Nominal categorical data |
| Complement NB | Learn class scores from other classes | Imbalanced text/count data |
| Semi-supervised / EM NB | Iteratively use confident unlabeled examples | Only with careful validation |
| Feature-selected / weighted NB | Select or weight features to reduce harmful dependence | Correlated or noisy features; tune only inside CV |
| Online / incremental NB | Update sufficient statistics as observations arrive | Streaming data and changing distributions |
| Shrinkage / regularized Gaussian Bayes | Stabilize variance/covariance estimates | Small samples or many features |
| Kernel density Bayes | Estimate flexible class-conditional densities | Non-Gaussian continuous distributions; bandwidth tuning needed |

These modifications are not universally better. Select variant and smoothing using training-only cross-validation. Calibration (e.g., sigmoid or isotonic calibration) can improve probability quality; evaluate with log loss, Brier score, and reliability plots, not accuracy alone.

### Computational cost

Training and prediction are approximately linear in the number of observed feature values for the standard independent-feature models. Store and compute log probabilities rather than products. For sparse counts, preserve sparse matrices. In high dimensions, use feature selection only inside each training fold to avoid leakage. For online updates, maintain class counts and per-feature sufficient statistics rather than retaining every row.

## MATLAB and Python examples

From the repository root:

```bash
python ml-knowledge/pattern-recognition/classification/naive-bayes/python/run_naive_bayes_demo.py
```

The Python demo writes its figures into `assets/`. It uses a fixed seed and a held-out test split. Dependencies: NumPy, SciPy, scikit-learn, and Matplotlib.

![Gaussian Naive Bayes decision regions and held-out examples](assets/gaussian_nb_decision_regions.png)

![Held-out accuracy by likelihood variant on the demo task](assets/naive_bayes_variant_comparison.png)

The variant chart is an illustrative, single-seed synthetic example. Inputs are transformed to match each likelihood's data domain, so treat it as a reproducible teaching figure rather than a controlled benchmark or a claim that one variant is generally superior.

In MATLAB, add the `matlab` folder to the path and run `run_naive_bayes_demo`. The toolbox-based example uses Statistics and Machine Learning Toolbox (`fitcnb`). The from-scratch Gaussian function only needs core MATLAB.

## Evaluation workflow

1. Identify feature types and choose a matching likelihood; encode nominal variables as categories.
2. Split data before fitting transforms, feature selection, or hyperparameter tuning.
3. Fit priors and likelihood parameters on training data only; tune smoothing/variance floors in cross-validation.
4. Report confusion matrix, per-class precision/recall/F1, balanced accuracy when classes are imbalanced, and calibration metrics when probabilities matter.
5. Compare with a baseline and inspect errors. Do not interpret a high posterior as certainty without calibration checks.

## Course materials

The supplied Word notes, `NB.fig`, and images are kept under `references/` and `assets/`. The original spelling and code are preserved in filenames with `_original`; cleaned implementations are separate. The course figure and image illustrate the full-covariance Gaussian classifier; the generated demo figures compare Gaussian NB predictions and variant performance on synthetic data.

## References

- D. J. C. MacKay, *Information Theory, Inference, and Learning Algorithms*, Bayesian inference chapters.
- K. P. Murphy, *Probabilistic Machine Learning: An Introduction*, Naive Bayes and generative classifiers.
- scikit-learn User Guide, Naive Bayes: https://scikit-learn.org/stable/modules/naive_bayes.html
- MATLAB documentation, `fitcnb`: https://www.mathworks.com/help/stats/fitcnb.html

## License and attribution

The original course files are included for educational continuity and attributed in their contents where available. Verify redistribution rights before reusing them outside this learning repository. The new examples are educational implementations; validate them for your own application.

