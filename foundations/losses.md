# Losses and Output Layers

## Regression

For target $y$ and prediction $\hat y$:

$$\ell_{\mathrm{MSE}}=\frac{1}{d}\|\hat y-y\|_2^2,\qquad
\ell_{\mathrm{MAE}}=\frac{1}{d}\|\hat y-y\|_1.$$

MSE penalizes large residuals quadratically; MAE is less sensitive to large residuals but has a nondifferentiable point at zero (handled with a subgradient). Huber loss is quadratic near zero and linear in the tails.

## Classification

Binary cross-entropy for logit $z$ and target $y\in\{0,1\}$ is

$$\ell=\log(1+e^z)-yz,$$

computed with a stable logits-based implementation. Multiclass cross-entropy uses logits and a class target. For imbalanced data, class weighting or sampling may change the optimized objective; report it and do not infer calibration from accuracy alone.

## Loss is not a metric

Training loss is optimized; evaluation metrics answer task-specific questions. Accuracy, balanced accuracy, precision/recall, F1, ROC-AUC, calibration error, MAE, and RMSE are not interchangeable. Select metrics before evaluation and preserve an untouched test set.
