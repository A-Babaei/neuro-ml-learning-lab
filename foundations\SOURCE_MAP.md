# Source map and editorial notes

## 2009 book

The supplied PDF’s contents pages list:

- Introductory chapter: definitions, brain inspiration, neuron models, directed graphs, feedback, architecture, knowledge representation, learning processes, and learning tasks.
- Chapter 1: Rosenblatt perceptron and convergence.
- Chapter 2: regression, MAP estimation, regularized least squares, model selection, and finite-sample considerations.
- Chapter 3: LMS, Wiener filtering, learning-rate behavior, and convergence.
- Chapter 4: MLPs, batch/online learning, backpropagation, XOR, learning heuristics, generalization, approximation, cross-validation, pruning, and convolutional networks.

The current foundations pages synthesize the introductory material and selected core mathematics. MLP training, perceptron theory, and regression/LMS should receive deeper standalone modules rather than be compressed into a single overview.

## 2006 book

Text extraction from the supplied 2006 PDF did not expose a readable contents page. This repository does not guess its chapter sequence. Verify the title page, authorship, edition, and table of contents against the physical/PDF copy before adding chapter-specific attribution.

## Editorial boundaries

- Textbook coverage and modern implementation advice are distinguished. Split hygiene, group-aware evaluation, stable logits APIs, Adam, and modern normalization are practical extensions, not attributed to the 2009 textbook’s exact chapter wording.
- A neural network family, a learning paradigm, an optimizer, and a loss are different kinds of concepts. The repository directory structure keeps those concepts separate.
- Equations use column-vector notation. Python examples store observations as rows; MATLAB examples likewise store each example by row for the toy data. Implementations state that convention explicitly.
- The book PDFs are not redistributed. They remain source references in the user’s local library.
