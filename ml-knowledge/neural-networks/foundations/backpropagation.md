# Backpropagation

Backpropagation applies the chain rule to compute derivatives of a network loss with respect to every parameter. It is not itself an optimizer; gradient descent, Adam, or another optimizer uses the resulting gradients.

For layers $z^{(\ell)}=W^{(\ell)}a^{(\ell-1)}+b^{(\ell)}$ and $a^{(\ell)}=\phi(z^{(\ell)})$, define $\delta^{(\ell)}=\partial J/\partial z^{(\ell)}$. Then

$$\delta^{(L)}=\nabla_{a^{(L)}}J\odot\phi'(z^{(L)}),$$

and for hidden layers,

$$\delta^{(\ell)}=((W^{(\ell+1)})^{\mathsf T}\delta^{(\ell+1)})\odot\phi'(z^{(\ell)}).$$

Parameter gradients are

$$\frac{\partial J}{\partial W^{(\ell)}}=\delta^{(\ell)}(a^{(\ell-1)})^{\mathsf T},\qquad
\frac{\partial J}{\partial b^{(\ell)}}=\delta^{(\ell)}.$$

For softmax with cross-entropy, the output-layer logit derivative simplifies to $\delta^{(L)}=p-y$ for a single example (or the corresponding batch average). This simplification assumes the stated target/loss convention.

## Practical checks

- Bias gradients sum over examples in a minibatch.
- Matrix dimensions should match the documented row/column convention.
- Compare against finite differences on a tiny network before training.
- Do not manually apply softmax twice when the loss API expects logits.
- Saturating activations and long recurrent chains can lead to small gradients; this motivates suitable initialization, activation choices, normalization, or architecture changes.
