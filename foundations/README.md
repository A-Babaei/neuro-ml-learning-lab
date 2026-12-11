# Neural Network Foundations

A mathematical and practical starting point for the neural-network sections of this repository. It introduces the common language used by later model-specific modules, with runnable MATLAB and Python examples.

## Learning path

1. [What a neural network is](concepts.md): neuron, layers, directed computation graphs, feedforward and feedback connections.
2. [Learning setups and tasks](learning-paradigms.md): supervised, unsupervised, self-supervised, semi-supervised, and reinforcement learning; classification, regression, representation, and control.
3. [Mathematical notation](mathematics.md): vectors, affine maps, parameter counts, losses, and empirical risk.
4. [Activation functions](activations.md): threshold, sigmoid, tanh, ReLU, leaky ReLU, and softmax.
5. [Losses and output layers](losses.md): regression and classification objectives, stable computation, and target encoding.
6. [Optimization](optimization.md): gradient descent, stochastic/minibatch updates, momentum, Adam, learning-rate schedules, and stopping.
7. [Backpropagation](backpropagation.md): chain rule, vectorized derivatives, and a worked two-layer derivation.
8. [Initialization and normalization](initialization.md): symmetry breaking, Xavier/Glorot, He initialization, and normalization placement.
9. [Generalization and evaluation](generalization.md): regularization, validation strategy, leakage, metrics, and reproducibility.
10. Run the [Python](python/) and [MATLAB](matlab/) examples, then complete [exercises](exercises/README.md).

## Scope and relationship to the supplied books

The 2009 source is Simon Haykin’s *Neural Networks and Learning Machines* (3rd edition). Its opening chapter introduces neural-network definitions, brain inspiration, neuron models, directed graphs, feedback, architectures, knowledge representation, learning processes, and learning tasks. Chapters 1–4 then develop the perceptron, regression/MAP estimation, LMS, and multilayer perceptrons/backpropagation. The foundations module follows this progression and adds modern implementation practices as clearly labeled extensions.

The supplied 2006 PDF is retained as a second reference for later cross-checking. Its text layer did not yield a readable contents page during extraction, so this module does not attribute specific chapter headings to that file. Check your edition and page references before citing it in coursework.

## Equations at a glance

An affine layer and activation are

$$z^{(\ell)}=W^{(\ell)}a^{(\ell-1)}+b^{(\ell)},\qquad
a^{(\ell)}=\phi^{(\ell)}(z^{(\ell)}).$$

For data $\{(x_i,y_i)\}_{i=1}^{N}$, empirical risk is

$$J(\theta)=\frac{1}{N}\sum_{i=1}^{N}\ell(f_\theta(x_i),y_i)+\lambda\Omega(\theta).$$

A gradient update is $\theta_{t+1}=\theta_t-\eta_t\nabla_\theta J(\theta_t)$; backpropagation computes this gradient efficiently by repeated applications of the chain rule. Full notation and caveats are in the linked topic pages.

## Runnable examples

Python (NumPy only):

```bash
python python/perceptron.py
python python/mlp_xor.py
```

MATLAB:

```matlab
run('matlab/perceptron_demo.m')
run('matlab/mlp_xor_demo.m')
```

The perceptron converges only when the labeled training set is linearly separable (under the standard assumptions). XOR is not linearly separable; the MLP example demonstrates why a hidden nonlinear layer is needed. A toy example is for learning mechanics, not evidence of real-world performance.

### Example outputs

![Perceptron decision boundary on the AND dataset](figures/perceptron_and.png)

![MLP loss and decision regions for XOR](figures/mlp_xor.png)

## Model-family directory map

The foundations folder establishes shared concepts; model-specific implementations belong in their own modules:

- Single-layer linear and threshold units → `../perceptron/` (planned)
- Multilayer perceptrons → [`../multilayer-perceptron/`](../multilayer-perceptron/)
- CNNs, recurrent networks, self-organizing maps, associative memories, and other families → separate sibling folders as each is completed.

## References

- Haykin, S. (2009). *Neural Networks and Learning Machines*, 3rd ed. Pearson. The supplied local copy is a study reference; this repository does not redistribute the book.
- Haykin, S. (2006). *Neural Network* (as named in the supplied PDF). Bibliographic details should be verified from the book’s title page before formal citation.

## Limitations

The activation/loss/optimizer pages provide standard definitions, not a proof that one choice is universally best. Numerical behavior depends on architecture, data scaling, initialization, optimizer settings, and task. Later modules should report those details and distinguish library APIs from implementations written from the equations.
