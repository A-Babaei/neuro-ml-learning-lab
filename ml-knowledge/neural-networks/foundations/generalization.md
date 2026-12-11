# Generalization, Regularization, and Evaluation

## Generalization

Training performance measures fit to observed examples. Generalization concerns performance on new examples drawn from the intended deployment setting. A small training loss alone does not establish generalization.

## Common controls

- L2 weight decay and, when suitable, L1 penalties
- Dropout or data augmentation, with task-appropriate assumptions
- Early stopping using validation data
- Model-size and feature-selection choices made without test-set feedback
- More representative training data

These techniques change training or model selection and should be reported. They do not guarantee improved test performance.

## Leakage-safe evaluation

1. Define the independent unit and deployment question (sample, subject, recording, session, or time period).
2. Split data before fitting any data-dependent transform.
3. Fit normalization, feature selection, imputation, and model parameters on training data only.
4. Use validation or nested cross-validation for hyperparameter/model selection.
5. Evaluate the final selected procedure once on a held-out test set.
6. Report class balance, metrics, uncertainty, random seeds, software versions, and all preprocessing.

For repeated measures or signals, random row splitting may put near-duplicate observations from the same subject/session on both sides. Use group-aware or temporal splitting when that matches intended use.

## Reproducibility checklist

- Dataset/source and inclusion criteria
- Input shape, units, and preprocessing
- Architecture, parameter count, activations, and initialization
- Loss, optimizer, learning rate/schedule, batch size, epochs, stopping
- Random seeds and software/library versions
- Split strategy and all metrics, including uncertainty where possible
