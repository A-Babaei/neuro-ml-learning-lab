"""From-scratch fully connected MLP regressor (NumPy, tanh hidden units, Adam)."""
from __future__ import annotations

import numpy as np


class MLPRegressorScratch:
    """Dense MLP for regression; rows are observations and outputs are linear.

    Feature and target scaling statistics are learned from training data only.
    Supports one or more hidden layers, multiple inputs, and multiple outputs.
    """

    def __init__(self, hidden_sizes=(20,), learning_rate=0.01, epochs=1500,
                 batch_size=32, l2=1e-4, seed=7, beta1=0.9, beta2=0.999,
                 epsilon=1e-8):
        self.hidden_sizes = tuple(hidden_sizes)
        self.learning_rate = float(learning_rate)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.l2 = float(l2)
        self.seed = seed
        self.beta1, self.beta2, self.epsilon = beta1, beta2, epsilon
        if not self.hidden_sizes or any(int(h) < 1 for h in self.hidden_sizes):
            raise ValueError("hidden_sizes must contain positive integers")
        if self.learning_rate <= 0 or self.epochs < 1 or self.batch_size < 1 or self.l2 < 0:
            raise ValueError("learning_rate, epochs, batch_size, or l2 is invalid")

    def _forward(self, X):
        activations = [X]
        for W, b in zip(self.weights[:-1], self.biases[:-1]):
            activations.append(np.tanh(activations[-1] @ W + b))
        prediction = activations[-1] @ self.weights[-1] + self.biases[-1]
        return activations, prediction

    def _loss(self, X, y):
        _, pred = self._forward(X)
        penalty = 0.5 * self.l2 * sum(np.sum(W * W) for W in self.weights)
        return float(np.mean((pred - y) ** 2) + penalty)

    def fit(self, X, y, validation_data=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if y.ndim == 1:
            y = y[:, None]
        if X.ndim != 2 or y.ndim != 2 or X.shape[0] != y.shape[0] or X.shape[0] < 2:
            raise ValueError("X and y must be finite row-oriented arrays with matching samples")
        if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
            raise ValueError("X and y must contain only finite values")
        self.x_mean = X.mean(axis=0)
        self.x_scale = X.std(axis=0)
        self.x_scale[self.x_scale == 0] = 1.0
        self.y_mean = y.mean(axis=0)
        self.y_scale = y.std(axis=0)
        self.y_scale[self.y_scale == 0] = 1.0
        self.n_outputs_ = y.shape[1]
        Xs, ys = (X - self.x_mean) / self.x_scale, (y - self.y_mean) / self.y_scale

        Xv = yv = None
        if validation_data is not None:
            Xv, yv = validation_data
            Xv, yv = np.asarray(Xv, float), np.asarray(yv, float)
            if yv.ndim == 1:
                yv = yv[:, None]
            if Xv.ndim != 2 or Xv.shape[1] != X.shape[1] or yv.shape != (Xv.shape[0], y.shape[1]):
                raise ValueError("validation_data shapes must match training features and targets")
            if not np.all(np.isfinite(Xv)) or not np.all(np.isfinite(yv)):
                raise ValueError("validation data must be finite")
            Xv, yv = (Xv - self.x_mean) / self.x_scale, (yv - self.y_mean) / self.y_scale

        rng = np.random.default_rng(self.seed)
        sizes = (X.shape[1],) + self.hidden_sizes + (y.shape[1],)
        self.weights = []
        self.biases = []
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
            limit = np.sqrt(6.0 / (fan_in + fan_out))
            self.weights.append(rng.uniform(-limit, limit, (fan_in, fan_out)))
            self.biases.append(np.zeros(fan_out))
        mw = [np.zeros_like(w) for w in self.weights]
        vw = [np.zeros_like(w) for w in self.weights]
        mb = [np.zeros_like(b) for b in self.biases]
        vb = [np.zeros_like(b) for b in self.biases]
        step = 0
        self.history = {"train_mse": [], "validation_mse": []}

        for _ in range(self.epochs):
            order = rng.permutation(Xs.shape[0])
            for start in range(0, len(order), self.batch_size):
                idx = order[start:start + self.batch_size]
                xb, yb = Xs[idx], ys[idx]
                acts, pred = self._forward(xb)
                delta = 2.0 * (pred - yb) / yb.size
                grad_w = [None] * len(self.weights)
                grad_b = [None] * len(self.biases)
                for layer in range(len(self.weights) - 1, -1, -1):
                    grad_w[layer] = acts[layer].T @ delta + self.l2 * self.weights[layer]
                    grad_b[layer] = delta.sum(axis=0)
                    if layer > 0:
                        delta = (delta @ self.weights[layer].T) * (1.0 - acts[layer] ** 2)
                step += 1
                for layer in range(len(self.weights)):
                    mw[layer] = self.beta1 * mw[layer] + (1-self.beta1) * grad_w[layer]
                    vw[layer] = self.beta2 * vw[layer] + (1-self.beta2) * grad_w[layer]**2
                    mb[layer] = self.beta1 * mb[layer] + (1-self.beta1) * grad_b[layer]
                    vb[layer] = self.beta2 * vb[layer] + (1-self.beta2) * grad_b[layer]**2
                    mwh = mw[layer] / (1-self.beta1**step)
                    vwh = vw[layer] / (1-self.beta2**step)
                    mbh = mb[layer] / (1-self.beta1**step)
                    vbh = vb[layer] / (1-self.beta2**step)
                    self.weights[layer] -= self.learning_rate * mwh / (np.sqrt(vwh)+self.epsilon)
                    self.biases[layer] -= self.learning_rate * mbh / (np.sqrt(vbh)+self.epsilon)
            tr_pred = self.predict(X).reshape(y.shape)
            self.history["train_mse"].append(float(np.mean((tr_pred-y)**2)))
            if Xv is not None:
                val_pred = self.predict((Xv*self.x_scale)+self.x_mean).reshape(yv.shape)
                self.history["validation_mse"].append(float(np.mean((val_pred-np.asarray(validation_data[1]).reshape(yv.shape))**2)))
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X[:, None]
        if X.ndim != 2 or X.shape[1] != len(self.x_mean):
            raise ValueError("X must be a row-oriented matrix with the fitted feature count")
        Xs = (X - self.x_mean) / self.x_scale
        _, pred = self._forward(Xs)
        result = pred * self.y_scale + self.y_mean
        return result[:, 0] if self.n_outputs_ == 1 else result
