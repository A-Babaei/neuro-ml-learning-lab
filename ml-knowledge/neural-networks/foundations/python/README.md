# Python examples

Both examples use NumPy and Matplotlib and implement the learning updates directly so the equations remain visible.

- `perceptron.py`: bias-augmented perceptron updates for a separable AND dataset; writes `../figures/perceptron_and.png`.
- `mlp_xor.py`: 2–hidden–1 MLP with tanh hidden units, sigmoid output, binary cross-entropy, and explicit vectorized backpropagation; writes `../figures/mlp_xor.png`.

Run from any working directory with:

```bash
python python/perceptron.py
python python/mlp_xor.py
```

These are educational reference implementations. They omit production concerns such as batching large datasets, checkpointing, robust logging, and broad hyperparameter search. The XOR result is deterministic for the listed seed/configuration but does not establish a general training guarantee.
