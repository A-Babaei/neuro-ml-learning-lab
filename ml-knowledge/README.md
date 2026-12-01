# Machine Learning, Signal Processing & Electrophysiology Knowledge Base

A personal, growing repository of concepts, course notes, worked examples, code, exercises, and projects from university study and independent learning.

## Topics

| Area | What belongs here |
| --- | --- |
| [Pattern Recognition](pattern-recognition/README.md) | Feature representations, statistical decision theory, classifiers, clustering, evaluation |
| [Biomedical Signal Processing](biomedical-signal-processing/README.md) | Acquisition, filtering, artifacts, analysis, and interpretation of physiological signals |
| [Signal Processing](signal-processing/README.md) | Array processing, spectral estimation, and spatial methods such as MUSIC |
| [Digital Signal Processing](digital-signal-processing/README.md) | Discrete-time signals and systems, transforms, sampling, and digital filters |
| [Electrophysiology](electrophysiology/README.md) | Electrical activity and measurement, including the [Hodgkin–Huxley model](electrophysiology/hodgkin-huxley/README.md) |
| [Brain–Computer Interfaces](bci/README.md) | EEG-based interfaces, signal preparation, feature extraction, spatial filtering, and evaluation |
| [Neural Networks](neural-networks/README.md) | [Multilayer perceptron](neural-networks/multilayer-perceptron/README.md), activations, backpropagation, and training practice |
| [Deep Learning](deep-learning/README.md) | Deep architectures, optimization, regularization, and practical workflows |
| [Independent Component Analysis](independent-component-analysis/README.md) | ICA assumptions, algorithms, diagnostics, and applications |
| [Blind Source Separation](blind-source-separation/README.md) | Recovering latent sources from mixtures, including ICA-based approaches |

## Suggested learning path

1. Review [digital signal processing](digital-signal-processing/README.md) and the foundations of probability and linear algebra.
2. Study [pattern recognition](pattern-recognition/README.md) and establish reliable evaluation practices.
3. Learn how signals are measured in [electrophysiology](electrophysiology/README.md) and handled in [biomedical signal processing](biomedical-signal-processing/README.md).
4. Explore [blind source separation](blind-source-separation/README.md) and [ICA](independent-component-analysis/README.md).
5. Build from [neural networks](neural-networks/README.md) into [deep learning](deep-learning/README.md).

This is one possible order; follow course prerequisites and your interests.

## Repository conventions

Each topic folder has `notes/`, `examples/`, `code/`, and `exercises/`. Put a short explanation and links to its contents in that topic's README. Prefer small, reproducible examples over large unannotated dumps.

- Give notebooks and scripts descriptive names, such as `welch_psd_eeg_demo.ipynb`.
- Record dataset provenance, license, preprocessing, and train/test split details. Do not commit private or identifiable health data.
- Distinguish established results from your interpretations; cite sources for borrowed ideas, figures, code, and datasets.
- Keep environment or dependency instructions beside projects that need them.
- Use the templates in [`templates/`](templates/) to keep notes and experiments consistent.

## Suggested note format

For a new concept, record: plain-language summary, motivation, assumptions, mathematical formulation, algorithm, strengths and limitations, a worked example, implementation notes, and references. See [the concept note template](templates/concept-note.md).

## Glossary and projects

- Add concise definitions to [`glossary/README.md`](glossary/README.md).
- Put end-to-end, multi-topic work under [`projects/`](projects/README.md).
- Track source datasets and access notes in [`datasets/README.md`](datasets/README.md).

## Status

This repository is a scaffold. Add and refine material as you revisit each course and validate your notes against lecture materials and primary references.
