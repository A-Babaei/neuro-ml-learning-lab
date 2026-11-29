# Pattern Recognition

This section collects methods for representing data, learning decision rules, discovering groups, and evaluating predictive systems.

## Current categories

- [Clustering](clustering/README.md): unsupervised grouping, starting with [K-means](clustering/k-means/README.md).
- [Classification](classification/README.md): supervised classification, starting with [weighted K-nearest neighbors](classification/weighted-knn/README.md).

Each method should include readable MATLAB and Python implementations, assumptions, examples, and notes on evaluation. The original course files are preserved in each method's `references/` directory; the updated implementations are documented separately.

Methods that use measured features to assign labels, discover groups, or describe structure.

## Core subjects

- feature extraction and scaling
- probability and Bayes decision rule
- linear classifiers
- support vector machines
- trees and ensembles
- nearest neighbors
- clustering
- dimensionality reduction
- class imbalance
- validation and performance metrics.

## Questions to explore

How do feature choices affect generalization? How should a classifier be evaluated when classes are imbalanced?

## Practical notes

Start with a small, well-documented dataset. Separate training, validation, and test data before tuning; report per-class metrics and uncertainty.

## Connections

Biomedical signal processing supplies features and data; pattern recognition supplies decision and evaluation methods. Neural networks are one family of pattern recognition models.

## Contents

- [Notes](notes/)
- [Examples](examples/)
- [Code](code/)
- [Exercises](exercises/)
- Add references in a eferences.md file as the topic grows.

## References to add

Record course materials and reliable books, papers, or documentation here. Include enough detail to find each source again.
