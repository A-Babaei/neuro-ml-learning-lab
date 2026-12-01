# Pattern Recognition

Pattern recognition uses measured features to assign labels, discover groups, and describe structure. This section is organized by learning task, with each method documenting its assumptions, evaluation, and reproducible MATLAB and Python examples.

## Categories and projects

- [Clustering](clustering/README.md): unsupervised grouping. Start with [K-means clustering](clustering/k-means/README.md), which includes MATLAB and Python implementations, a generated example, the original course script, the supplied notes, and the saved figures.
- [Classification](classification/README.md): supervised prediction of class labels. Start with [weighted K-nearest neighbors](classification/weighted-knn/README.md), [support vector machines](classification/svm/README.md), and [Naive Bayes](classification/naive-bayes/README.md), with MATLAB and Python implementations.
- [Support vector regression](regression/svr/README.md): epsilon-SVR library and quadratic-programming implementations, including the supplied university materials.
- [Optimization](optimization/README.md): evolutionary search methods, including a real-coded genetic algorithm with MATLAB and Python implementations.

## Core subjects

- Feature extraction, representation, and scaling
- Probability, statistical decision theory, and Bayes classifiers
- Linear classifiers, support vector machines, trees, and ensembles
- Nearest-neighbor methods and clustering
- Dimensionality reduction and feature selection
- Class imbalance, cross-validation, and performance metrics

## Suggested workflow

1. Inspect the observations, labels, feature units, missing values, and class balance.
2. Split data into training, validation, and test sets before model selection.
3. Fit preprocessing using training data only; apply the fitted transformation to validation and test data.
4. Compare reasonable baselines and tune parameters on validation data or with cross-validation.
5. Report appropriate per-class metrics, uncertainty, and important limitations.
6. Save code, parameters, random seeds, environment information, and data provenance so the analysis can be reproduced.

## Repository conventions

Each method lives in its own subdirectory. Keep the explanatory README close to the code, separate `matlab/` and `python/` versions, and preserve supplied source materials under `references/`. Distinguish original course code from maintained implementations. Do not commit private or identifiable health data; record dataset sources, licenses, preprocessing, and access conditions.

## Existing study folders

- [Notes](notes/)
- [Examples](examples/)
- [Code](code/)
- [Exercises](exercises/)

## Connections

Biomedical signal processing supplies features and data for many recognition tasks. ICA and other blind source separation methods can provide representations for later clustering or classification. Neural networks are one family of learned models; compare them with simpler baselines before drawing conclusions.

