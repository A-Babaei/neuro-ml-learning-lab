# Neural Network Concepts

## Computational neuron

Given input $x\in\mathbb{R}^{d}$, weights $w\in\mathbb{R}^{d}$, bias $b$, and activation $\phi$, a neuron computes

$$z=w^{\mathsf T}x+b,\qquad y=\phi(z).$$

The weights control input contributions; the bias shifts the activation threshold. A single affine neuron followed by a threshold or sigmoid has a linear decision boundary in the input space.

## Layers and directed computation graphs

A layer applies an affine transformation and an element-wise nonlinearity. Stacking layers composes functions. In a feedforward network, edges carry values from earlier to later computation stages and the graph is acyclic. In a recurrent/feedback network, state from earlier time steps can influence later outputs; its behavior is described by a state-update rule, not just a static stack.

## Network architecture versus learning algorithm

Architecture specifies units, connections, and state. A learning algorithm changes parameters from data or interaction. A loss/objective defines what is optimized. For example, an MLP is an architecture; backpropagation is a gradient-computation procedure; SGD is an optimizer; cross-entropy is a loss.

## Parameter count

For fully connected layers with widths $d_0,d_1,\ldots,d_L$, including a bias per output unit,

$$P=\sum_{\ell=1}^{L}(d_{\ell-1}+1)d_\ell.$$

This count is a first check for dimensions and over-parameterization; convolutional and shared-weight networks need architecture-specific counting.

## Representation

Intermediate activations transform an input into representations useful for later computation. Hidden units are not automatically interpretable concepts, and a learned representation does not guarantee causal or biological meaning.
