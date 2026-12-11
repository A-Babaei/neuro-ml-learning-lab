# Exercises

Use the [Python](../python/) and [MATLAB](../matlab/) examples as references. Keep development examples separate from held-out evaluation data.

1. Draw the computation graph for a single affine neuron and a two-layer MLP. Label each tensor shape.
2. Show that a thresholded affine neuron creates a hyperplane decision boundary. Explain why it cannot represent XOR.
3. Implement sigmoid, tanh, ReLU, and softmax; plot each and its derivative. Check numerical stability for logits of large magnitude.
4. Derive the gradient of half squared error for one affine neuron and compare with finite differences.
5. Trace backpropagation through a 2–2–1 network by hand for one example.
6. Train the perceptron on a linearly separable dataset. Add one contradictory/noisy point and observe convergence behavior.
7. Compare batch and minibatch gradient descent on a small regression problem using identical initialization.
8. Design a leakage-safe subject-wise split for EEG or another repeated-measures dataset. Explain which transformations must be fit inside each training fold.
9. Change the XOR MLP hidden width and initialization seed. Report the seed, loss, convergence status, and decision regions.

For each exercise, include the mathematical statement, shape/unit assumptions, code, figure or metrics, and a short limitations note.
