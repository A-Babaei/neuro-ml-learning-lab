# Initialization and Normalization

## Why initialization matters

Identical initial weights in a layer keep symmetric units identical under gradient updates. Random initialization breaks this symmetry. Scale also matters: very small activations/gradients can vanish, while very large values can grow through depth.

For a layer with fan-in $n_{\mathrm{in}}$ and fan-out $n_{\mathrm{out}}$, common variance-scaled initializers include:

$$W_{ij}\sim\mathcal{U}\!\left(-\sqrt{\frac{6}{n_{\mathrm{in}}+n_{\mathrm{out}}}},\sqrt{\frac{6}{n_{\mathrm{in}}+n_{\mathrm{out}}}}\right)$$

(Glorot/Xavier uniform), and He normal with variance approximately $2/n_{\mathrm{in}}$ for ReLU-like activations. Exact initializer variants depend on activation and library convention. Biases are commonly initialized to zero or a small documented value.

## Normalization

Input standardization is fit on training data and then applied unchanged to validation/test data. Batch normalization, layer normalization, and related operations normalize internal activations differently; they are architecture components with train/inference behavior, not substitutes for leakage-safe dataset preprocessing.

Never fit scaling statistics on the full dataset before cross-validation. Fit every data-dependent transform inside the training fold.
