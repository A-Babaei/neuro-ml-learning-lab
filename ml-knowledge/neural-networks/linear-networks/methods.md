# Methods and Model Selection

## Perceptron

Choose it to learn a simple online, mistake-driven linear classifier. It is interpretable and efficient. It has no probability calibration, and its update does not minimize squared error or logistic loss. For overlapping classes, it may keep changing indefinitely.

## Adaline / LMS

Choose it to study adaptive linear filtering or online least-squares learning. The score is real-valued, allowing residual tracking. The LMS step-size controls convergence and stability. Inputs often need sensible scale; correlated features can slow learning.

## Batch least squares

Choose it as a compact baseline for continuous targets. Use a stable least-squares solver instead of forming and inverting $X^\mathsf{T}X$. The method is sensitive to outliers and may have high variance with collinear features.

## Ridge

Choose ridge when correlated predictors or limited samples make ordinary least squares unstable. Select regularization with validation or nested cross-validation. Fit input scaling and regularization only within each training fold.

## Logistic regression distinction

Logistic regression is also linear in its input representation, but it models class probabilities through a sigmoid/softmax and is generally optimized using log-likelihood/cross-entropy. It is not the same objective as perceptron or Adaline. It is included as a library comparison option, not treated as an Adaline variant.

## Comparison protocol

For a fair comparison, use the same split, input features, class mapping, and preprocessing. Report the objective actually optimized, learning rate/regularization, stopping rule, and metrics. For synthetic separable data, report whether the perceptron converged; for regression, report residual metrics on held-out data.
