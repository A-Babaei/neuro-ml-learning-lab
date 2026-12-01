# Multilayer Perceptron (MLP)

This section studies a fully connected feed-forward neural network for **regression**, using the supplied noisy sine-wave example as its starting point. The folder contains built-in-library and from-scratch versions in both MATLAB and Python, a reproducible train/validation/test demonstration, mathematical notes, and the original course materials.

## Review of the supplied materials

The Word notes repeat the supplied MATLAB script. Their title says “Classifier,” but the code predicts a continuous response, so this is a regression example. “Multiple Linear Perceptron” is also a nonstandard expansion: MLP conventionally means **multilayer perceptron**.

The original code generates $y=\sin(x)+u$, where $u$ is uniform on $[0,0.3]$. That noise has a positive mean of $0.15$, so the target is systematically shifted upward. It shuffles the observations, trains on every sample, and then evaluates on those same training observations; the resulting prediction plot is an in-sample fit, not a held-out test result. The plotted learning curve uses per-sample errors collected while weights are changing during each epoch, rather than evaluating one fixed end-of-epoch model on the full training set. The script also updates output weights before calculating hidden-layer gradients, so that hidden update does not use the same pre-update network parameters as a standard backpropagation step. Finally, the source sets `nhid=20` while the supplied plot title says “10 Hide Neuron.”

These are corrected in the maintained demos. They generate zero-mean Gaussian noise, split samples before fitting, compute epoch-level train and validation MSE from fixed model snapshots, use a consistent backpropagation gradient, and report test-set performance separately. Your supplied script, document, MATLAB figure, and PNG figures are retained unchanged in `references/`.

## Model and mathematical formulation

For a batch of $N$ observations with $D$ input features and $Q$ continuous outputs, let $\mathbf{a}^{(0)}=\mathbf{x}$. A network with $L$ hidden layers computes

$$
\mathbf{z}^{(\ell)}=\mathbf{W}^{(\ell)}\mathbf{a}^{(\ell-1)}+\mathbf{b}^{(\ell)},\qquad
\mathbf{a}^{(\ell)}=\tanh(\mathbf{z}^{(\ell)}),\quad \ell=1,\ldots,L,
$$

and a linear output layer

$$
\widehat{\mathbf{y}}=\mathbf{W}^{(L+1)}\mathbf{a}^{(L)}+\mathbf{b}^{(L+1)}.
$$

The from-scratch implementation minimizes mean squared error with L2 weight regularization:

$$
\mathcal{L}=\frac{1}{NQ}\sum_{i=1}^{N}\sum_{q=1}^{Q}(\widehat{y}_{iq}-y_{iq})^2
+\frac{\lambda}{2}\sum_{\ell=1}^{L+1}\|\mathbf{W}^{(\ell)}\|_F^2.
$$

For the linear output, the batch error derivative is proportional to $\widehat{\mathbf{y}}-\mathbf{y}$. Backpropagation propagates it through each hidden layer using $\tanh'(z)=1-\tanh^2(z)$. Adam then uses bias-corrected first and second gradient moments to update weights and biases. The implementation standardizes inputs and targets using training-set statistics only and reverses target scaling for predictions.

The library versions use their library's training procedure and regularization semantics; they are not expected to produce identical weights or learning curves to the from-scratch Adam implementation. The example uses one hidden layer with 20 tanh units and a linear output. The scratch trainer accepts any positive hidden-layer width sequence, multiple input features, and multiple regression outputs.

## Results

The figure compares the custom NumPy/Adam implementation and scikit-learn on one fixed random split. The solid curves are fitted models, the dashed curve is the underlying noiseless function, and orange points are held-out test samples. The test MSE values printed by the demo summarize that one seeded run and should not be treated as a general performance guarantee.

![MLP regression predictions and training/validation learning curves](assets/mlp_regression_results.png)

The demonstration uses 240 samples from $x\sim\operatorname{Uniform}(-10,10)$ with $y=\sin(x)+\epsilon$, $\epsilon\sim\mathcal{N}(0,0.15^2)$. It creates disjoint training (168), validation (36), and test (36) sets before fitting. The validation set is used to monitor the from-scratch training curve; the test set is held out for final metric reporting.

## Implementations

| Purpose | MATLAB | Python |
| --- | --- | --- |
| Built-in regression MLP | [`mlp_library.m`](matlab/mlp_library.m) using `fitrnet` | [`mlp_library.py`](python/mlp_library.py) using `sklearn.neural_network.MLPRegressor` |
| From-scratch MLP | [`mlp_train.m`](matlab/mlp_train.m) and [`mlp_predict.m`](matlab/mlp_predict.m) | [`mlp_scratch.py`](python/mlp_scratch.py) |
| Reproducible demo | [`run_demo.m`](matlab/run_demo.m) | [`run_demo.py`](python/run_demo.py) |

MATLAB's built-in `fitrnet` requires Statistics and Machine Learning Toolbox. MathWorks marks the legacy `fitnet` function for future removal and points to `fitrnet` for simple regression workflows; this repository therefore uses `fitrnet` for its built-in MATLAB version. In Python, install the listed dependencies before running the demo:

```bash
python -m pip install -r python/requirements.txt
python python/run_demo.py
```

The Python implementation uses Python 3.10 or later. In MATLAB, change to this directory and run `matlab/run_demo.m`. The MATLAB demo writes a MATLAB-generated result image to `assets/mlp_regression_results_matlab.png` when run. The built-in wrapper requires Statistics and Machine Learning Toolbox; the from-scratch code uses base MATLAB features. Both library wrappers predict continuous values; for classification, use a classifier with an appropriate output/loss (for example `MLPClassifier`) and classification metrics instead of interpreting regression outputs as class probabilities.

## Perceptron and MLP distinction

The supplied perceptron diagram and convergence table illustrate a **single-layer binary perceptron**, not this multilayer regression network. A classical perceptron uses a hard threshold/sign activation and a perceptron update for linearly separable binary data. An MLP has one or more hidden layers and is trained by differentiable backpropagation; for this regression example it uses tanh hidden activations and a linear output. The supplied historical illustrations are preserved for context:

![Single-layer perceptron signal-flow diagram from the supplied notes](references/perceptron_example.png)

![Perceptron convergence algorithm from the supplied notes](references/perceptron_algorithm.png)

## Practical guidance and limitations

- Scale predictors using training-set statistics. Keep validation and test samples out of fitting and preprocessing.
- Tune architecture, regularization, and training settings using validation data or cross-validation; evaluate final choices once on held-out test data.
- Set random seeds for reproducibility, while recognizing that library versions and numerical backends can change exact results.
- MLP optimization is non-convex; different initial weights can reach different solutions. A decreasing training error alone does not establish generalization.
- Choose hidden width and regularization based on the dataset. More units are not automatically better, and a small synthetic example does not validate biomedical performance.
- For classification, change the output activation, loss, target encoding, and evaluation metrics to match the class problem.

## References

- F. Rosenblatt, “The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain,” *Psychological Review*, 65(6), 386–408, 1958.
- D. E. Rumelhart, G. E. Hinton, and R. J. Williams, “Learning Representations by Back-Propagating Errors,” *Nature*, 323, 533–536, 1986.
- MathWorks, [`fitrnet`](https://www.mathworks.com/help/stats/fitrnet.html) and [legacy `fitnet` migration guidance](https://www.mathworks.com/help/deeplearning/ref/fitnet.html).
- scikit-learn, [`MLPRegressor`](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPRegressor.html).
