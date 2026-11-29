# Classification

Classification learns a mapping from labeled examples to class labels for new observations. Reliable evaluation requires separating training and test data before tuning parameters.

## Methods

- [Weighted K-nearest neighbors](weighted-knn/README.md): a non-parametric classifier that combines labels from nearby training observations using distance-dependent votes.

## Suggested workflow

1. Confirm labels, feature meaning, and class balance.
2. Split data into train, validation, and test partitions before model selection.
3. Scale features using statistics fitted on the training partition when the selected distance is scale-sensitive.
4. Tune the neighbor count, distance, and weighting rule with cross-validation on training data.
5. Report per-class precision/recall, a confusion matrix, and uncertainty; do not rely on accuracy alone for imbalanced data.
