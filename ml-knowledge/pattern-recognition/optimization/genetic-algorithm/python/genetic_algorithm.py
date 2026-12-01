"""A small real-coded genetic algorithm with tournament selection."""
from __future__ import annotations

from collections.abc import Callable
import numpy as np


def genetic_algorithm(
    objective: Callable[[np.ndarray], float],
    n_genes: int,
    population_size: int = 60,
    n_generations: int = 200,
    crossover_prob: float = 0.8,
    mutation_prob: float | None = None,
    bounds: tuple[float, float] | tuple[np.ndarray, np.ndarray] = (0.0, 1.0),
    tournament_size: int = 3,
    elite_count: int = 2,
    maximize: bool = True,
    seed: int | None = None,
    return_history: bool = False,
):
    """Optimize a scalar objective over box bounds.

    Mutation independently resets selected genes uniformly within their bounds.
    The objective must return one finite scalar for each candidate.
    Returns ``(best_x, best_value)`` or ``(best_x, best_value, history)``.
    """
    if not callable(objective):
        raise TypeError("objective must be callable")
    if not isinstance(n_genes, (int, np.integer)) or n_genes < 1:
        raise ValueError("n_genes must be a positive integer")
    if not isinstance(population_size, (int, np.integer)) or population_size < 2:
        raise ValueError("population_size must be an integer >= 2")
    if not isinstance(n_generations, (int, np.integer)) or n_generations < 1:
        raise ValueError("n_generations must be a positive integer")
    if not 0 <= crossover_prob <= 1:
        raise ValueError("crossover_prob must be in [0, 1]")
    if mutation_prob is None:
        mutation_prob = 1.0 / n_genes
    if not 0 <= mutation_prob <= 1:
        raise ValueError("mutation_prob must be in [0, 1]")
    if not isinstance(tournament_size, (int, np.integer)) or tournament_size < 1:
        raise ValueError("tournament_size must be a positive integer")
    if not isinstance(elite_count, (int, np.integer)) or not 1 <= elite_count < population_size:
        raise ValueError("elite_count must be in [1, population_size-1]")

    if len(bounds) != 2:
        raise ValueError("bounds must be (lower, upper)")
    lower = np.broadcast_to(np.asarray(bounds[0], dtype=float), (n_genes,)).copy()
    upper = np.broadcast_to(np.asarray(bounds[1], dtype=float), (n_genes,)).copy()
    if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)) or np.any(lower >= upper):
        raise ValueError("each bound must be finite and satisfy lower < upper")

    rng = np.random.default_rng(seed)
    population = rng.uniform(lower, upper, size=(population_size, n_genes))
    direction = 1.0 if maximize else -1.0
    history = []

    def evaluate(pop):
        values = np.asarray([objective(ind.copy()) for ind in pop], dtype=float)
        if values.shape != (len(pop),) or not np.all(np.isfinite(values)):
            raise ValueError("objective must return one finite scalar per candidate")
        return values

    def select_parent(scores):
        contestants = rng.integers(0, population_size, size=tournament_size)
        return int(contestants[np.argmax(scores[contestants])])

    for _ in range(n_generations):
        values = evaluate(population)
        scores = direction * values
        order = np.argsort(scores)[::-1]
        population, values, scores = population[order], values[order], scores[order]
        history.append(values[0])
        next_population = [ind.copy() for ind in population[:elite_count]]

        while len(next_population) < population_size:
            p1, p2 = population[select_parent(scores)], population[select_parent(scores)]
            c1, c2 = p1.copy(), p2.copy()
            if n_genes > 1 and rng.random() < crossover_prob:
                cut = int(rng.integers(1, n_genes))
                c1[cut:], c2[cut:] = p2[cut:], p1[cut:]
            for child in (c1, c2):
                mask = rng.random(n_genes) < mutation_prob
                child[mask] = rng.uniform(lower[mask], upper[mask])
                next_population.append(child)
                if len(next_population) == population_size:
                    break
        population = np.asarray(next_population)

    final_values = evaluate(population)
    best_idx = int(np.argmax(direction * final_values))
    best_x, best_value = population[best_idx].copy(), float(final_values[best_idx])
    history.append(best_value)
    return (best_x, best_value, np.asarray(history)) if return_history else (best_x, best_value)
