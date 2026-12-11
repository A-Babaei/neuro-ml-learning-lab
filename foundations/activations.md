# Activation Functions

For scalar pre-activation $z$, common choices are:

| Function | Definition | Derivative / note |
|---|---|---|
| Threshold | $\mathbf{1}[z\ge0]$ | Not differentiable at zero; unsuitable for ordinary gradient backpropagation. |
| Sigmoid | $\sigma(z)=1/(1+e^{-z})$ | $\sigma(z)(1-\sigma(z))$; saturates for large $|z|$. |
| Tanh | $\tanh z$ | $1-\tanh^2 z$; zero-centered but saturating. |
| ReLU | $\max(0,z)$ | 1 for $z>0$, 0 for $z<0; convention at 0 varies. |
| Leaky ReLU | $\max(\alpha z,z)$ | Small negative-side slope $\alpha$. |
| Softmax | $e^{z_k}/\sum_j e^{z_j}$ | Vector normalization for mutually exclusive classes; use with logits-aware loss. |

Hidden-layer activations provide nonlinearity. A stack of affine maps without nonlinear activations is still one affine map. Output activation should match the target: linear for unconstrained regression, sigmoid for binary probabilities, and softmax for mutually exclusive classes. Multi-label classification typically uses independent sigmoids rather than one softmax.

Numerical note: calculate sigmoid with stable routines and cross-entropy from logits when possible; avoid taking `log(0)` after manually clipping a softmax unless the clipping procedure is justified.
