"""Train scratch and library MLP regressors and save a held-out evaluation figure."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from mlp_library import build_mlp_regressor
from mlp_scratch import MLPRegressorScratch


def main():
    rng = np.random.default_rng(2026)
    x = rng.uniform(-10, 10, 240)
    y = np.sin(x) + rng.normal(0, 0.15, x.size)
    order = rng.permutation(x.size)
    n_train, n_val = 168, 36
    train, val, test = order[:n_train], order[n_train:n_train+n_val], order[n_train+n_val:]
    X = x[:, None]
    scratch = MLPRegressorScratch(hidden_sizes=(20,), learning_rate=0.01,
                                  epochs=3500, batch_size=32, l2=1e-4, seed=11)
    scratch.fit(X[train], y[train], validation_data=(X[val], y[val]))
    library = build_mlp_regressor(hidden_sizes=(20,), random_state=11)
    library.fit(X[train], y[train])

    grid = np.linspace(-10, 10, 500)[:, None]
    pred_scratch = scratch.predict(grid)
    pred_library = library.predict(grid)
    test_scratch = scratch.predict(X[test])
    test_library = library.predict(X[test])
    mse_scratch = np.mean((y[test]-test_scratch)**2)
    mse_library = np.mean((y[test]-test_library)**2)

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), constrained_layout=False)
    fig.subplots_adjust(left=0.11, right=0.97, top=0.88, bottom=0.08, hspace=0.32)
    ax = axes[0]
    ax.scatter(x[train], y[train], s=17, alpha=0.35, color="#8394a8", label="Training observations")
    ax.scatter(x[test], y[test], s=27, color="#d98232", edgecolor="white", linewidth=0.4, label="Held-out test observations")
    ax.plot(grid[:, 0], np.sin(grid[:, 0]), color="#202b3c", linestyle="--", linewidth=1.6, label="Underlying sin(x)")
    ax.plot(grid[:, 0], pred_scratch, color="#1758a6", linewidth=2, label=f"From scratch (test MSE {mse_scratch:.3f})")
    ax.plot(grid[:, 0], pred_library, color="#bd443b", linewidth=1.8, label=f"scikit-learn (test MSE {mse_library:.3f})")
    ax.set(title="MLP Regression on Noisy Sine Data", xlabel="x", ylabel="y")
    ax.grid(True, alpha=0.25)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.98),
               ncol=3, frameon=False, fontsize=9)
    axes[1].plot(scratch.history["train_mse"], color="#1758a6", label="Training MSE")
    axes[1].plot(scratch.history["validation_mse"], color="#bd443b", label="Validation MSE")
    axes[1].set(title="From-Scratch MLP Learning Curves", xlabel="Epoch", ylabel="MSE (original target scale)")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend()
    output = Path(__file__).resolve().parents[1] / "assets" / "mlp_regression_results.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    print(f"Test MSE (from scratch): {mse_scratch:.6f}")
    print(f"Test MSE (scikit-learn): {mse_library:.6f}")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
