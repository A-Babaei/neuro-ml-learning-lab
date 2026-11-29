# Classification

Classification learns a mapping from labeled examples to class labels for new observations. Reliable evaluation requires separating training and test data before tuning parameters.

## Methods

- [K-nearest neighbors](weighted-knn/README.md): compare plain KNN, weighted KNN (WKNN), and distance-weighted KNN (DWKNN), including mathematical formulations and MATLAB/Python implementations.
- [Support vector machines](svm/README.md): linear and kernel SVM classification, library and from-scratch implementations, model selection, and important variants.
- [Naive Bayes and Bayesian classification](naive-bayes/README.md): Gaussian, Multinomial, Bernoulli, Categorical, Complement, optimized variants, mathematical formulations, and MATLAB/Python examples.

## Suggested workflow

1. Confirm label meanings, feature types, class balance, and missing-value policy.
2. Split data into train, validation, and test partitions before model selection.
3. Fit scaling, encoding, feature selection, and calibration using training data only; scale when the selected method requires it.
4. Tune model-specific settings inside cross-validation on training data.
5. Report per-class precision/recall, a confusion matrix, and uncertainty; include calibration metrics when predicted probabilities matter.

