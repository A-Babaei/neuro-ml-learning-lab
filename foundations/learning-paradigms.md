# Learning Paradigms and Tasks

## Learning paradigms

- **Supervised:** examples pair inputs with targets; optimize prediction error.
- **Unsupervised:** discover structure without target labels, such as clusters or low-dimensional representations.
- **Self-supervised:** construct prediction targets from the input itself; useful for pretraining representations.
- **Semi-supervised:** use labeled and unlabeled examples with explicit assumptions/objectives.
- **Reinforcement learning:** an agent selects actions and receives rewards; the objective concerns long-term return.

These are problem formulations, not network architectures. One architecture can be trained under more than one paradigm.

## Common task types

| Task | Output | Typical objective |
|---|---|---|
| Binary classification | one logit/probability | binary cross-entropy |
| Multiclass classification | one score per class | softmax cross-entropy |
| Regression | real-valued vector | squared or absolute error |
| Sequence prediction | outputs indexed by time | task-specific sequence loss |
| Representation learning | embedding or reconstruction | contrastive, reconstruction, or probabilistic loss |
| Control | action/value/policy | reward or value objective |

## Dataset partitions

Use training data to fit parameters, validation data to select model/configuration, and test data once for a final estimate. For time series, subjects, sessions, or repeated measurements, random sample splitting can leak subject- or time-specific information; split at the independent unit relevant to the intended deployment.
