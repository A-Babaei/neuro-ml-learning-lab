# Classification

Classification learns a mapping from labeled examples to class labels for new observations. Reliable evaluation requires separating training and test data before tuning parameters.

## Methods

- [K-nearest neighbors](weighted-knn/README.md): compare plain KNN, weighted KNN (WKNN), and distance-weighted KNN (DWKNN), including mathematical formulations and MATLAB/Python implementations.
- [Support vector machines](svm/README.md): linear and kernel SVM classification, library and from-scratch implementations, model selection, and important variants.

## Suggested workflow

1. Confirm labels, feature meaning, and class balance.
2. Split data into train, validation, and test partitions before model selection.
3. Scale features using statistics fitted on the training partition when the selected distance is scale-sensitive.
4. Tune the neighbor count, distance, and weighting rule with cross-validation on training data.
5. Report per-class precision/recall, a confusion matrix, and uncertainty; do not rely on accuracy alone for imbalanced data.

