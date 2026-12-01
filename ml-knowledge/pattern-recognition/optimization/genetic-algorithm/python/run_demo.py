"""Reproducible bounded quadratic maximization example."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from genetic_algorithm import genetic_algorithm


def objective(x):
    return -float(np.sum((x - 0.25) ** 2))


def main():
    best_x, best_f, history = genetic_algorithm(
        objective, n_genes=8, population_size=80, n_generations=250,
        crossover_prob=0.8, mutation_prob=1/8, bounds=(0, 1),
        tournament_size=3, elite_count=2, seed=17, return_history=True,
    )
    fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
    ax.plot(np.arange(len(history)), history, color="#1558a6", linewidth=2)
    ax.axhline(0, color="#b33a3a", linestyle="--", linewidth=1.2,
               label="Known global optimum")
    ax.set(xlabel="Generation", ylabel="Best-so-far objective value",
           title="Real-Coded Genetic Algorithm Convergence")
    ax.grid(True, alpha=0.3)
    ax.legend()
    output = Path(__file__).resolve().parents[1] / "assets" / "ga_convergence.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    print("Best candidate:", np.round(best_x, 5))
    print("Best objective value:", best_f)
    print("Saved figure:", output)


if __name__ == "__main__":
    main()
