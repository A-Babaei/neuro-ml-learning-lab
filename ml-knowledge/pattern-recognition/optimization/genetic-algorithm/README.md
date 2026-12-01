# Genetic Algorithm (GA)

A genetic algorithm is a population-based stochastic search method inspired by selection and variation. This example develops the continuous, real-coded maximization algorithm in the supplied MATLAB script, documents its choices, and provides parallel MATLAB and Python implementations.

## What the supplied script does

`Genetic.m` represents each candidate as a vector in $[0,1]^D$ and assumes the objective is to be **maximized**. Each generation it ranks candidates, copies the best two unchanged (elitism), selects parents by size-three tournament, applies one-point crossover with a user-specified probability, and independently replaces each gene by a uniform random value with the mutation probability. It is a real-coded GA, despite using a crossover operator often introduced with binary strings.

The original is a useful teaching sketch, but lacks argument and objective validation, assumes at least two genes and two individuals, and relies on global random state. It also silently discards an extra child for odd population sizes. The implementations here validate inputs, accept reproducible random generators/seeds, support arbitrary finite lower and upper bounds, handle odd population sizes cleanly, and make the objective direction explicit. The original source is retained unchanged in `references/Genetic_original.m`.

## Mathematical formulation

Let a population at generation $t$ be $\mathcal{P}_t=\{\mathbf{x}_{t,1},\ldots,\mathbf{x}_{t,P}\}$, where $\mathbf{x}\in\mathbb{R}^D$ and $\ell_j\le x_j\le u_j$. For maximization, the objective (fitness) is $f(\mathbf{x})$; minimization can be expressed by maximizing $-f(\mathbf{x})$ or by setting the implementation's `maximize=False` option.

### Tournament selection

For each parent, sample $q$ population indices independently (with replacement) and choose the sampled candidate with the best objective value:

$$
\mathbf{p}=\operatorname*{arg\,best}_{\mathbf{x}\in\text{sample}_q(\mathcal{P}_t)} f(\mathbf{x}).
$$

Larger tournaments increase selection pressure and can reduce population diversity.

### One-point crossover

For two parents $\mathbf{p}_1,\mathbf{p}_2\in\mathbb{R}^D$, choose a cut $c\in\{1,\ldots,D-1\}$ and form

$$
\mathbf{c}_1=(p_{1,1:c},p_{2,c+1:D}),\qquad
\mathbf{c}_2=(p_{2,1:c},p_{1,c+1:D}).
$$

With probability $p_c$, exchange tails; otherwise the children are copies. This operator requires $D\ge2$. For a single-variable problem, crossover is skipped.

### Random-reset mutation and elitism

Each gene is independently mutated with probability $p_m$. A mutated gene is drawn uniformly from its allowed interval:

$$
c_j\leftarrow\operatorname{Uniform}(\ell_j,u_j).
$$

The top $E$ candidates are copied to the next generation unchanged (elitism). Elitism preserves the best-so-far objective under a deterministic objective, but can also hasten loss of diversity if too many elites are retained.

## Algorithm outline

1. Sample an initial population uniformly inside the bounds.
2. Evaluate every candidate and rank by objective direction.
3. Save the best candidate; copy the elite candidates to the next population.
4. Repeatedly select parent pairs, optionally cross them, mutate genes, and append children until the population is full.
5. Stop after the chosen generation count and return the best individual and its objective value.

This basic GA does not guarantee a global optimum. Its behavior depends on representation, bounds, population size, selection pressure, crossover/mutation rates, objective scaling, and random seed. For noisy objectives, reevaluate or average candidate scores; for constrained problems, use a principled repair, penalty, or feasibility-ranking strategy rather than silently clipping every candidate.

## Example result

The included demo maximizes $f(\mathbf{x})=-\sum_{j=1}^{8}(x_j-0.25)^2$ over $[0,1]^8$, whose known global optimum is $\mathbf{x}^*=(0.25,\ldots,0.25)$ with $f(\mathbf{x}^*)=0$. The plot shows best-so-far fitness across generations for a fixed seed; it is an illustrative run, not a benchmark claim.

![GA convergence on a bounded quadratic objective](assets/ga_convergence.png)

## Files and usage

- `python/genetic_algorithm.py`: from-scratch real-coded GA.
- `python/run_demo.py`: deterministic demonstration and figure generation.
- `python/requirements.txt`: NumPy and Matplotlib.
- `matlab/genetic_algorithm.m`: MATLAB implementation and local tournament helper.
- `matlab/run_demo.m`: seeded MATLAB demonstration and figure export.
- `references/Genetic_original.m`: user's original MATLAB script, unchanged.

Run the Python demo from this directory:

```bash
python -m pip install -r python/requirements.txt
python python/run_demo.py
```

In MATLAB, change into this folder and run `matlab/run_demo.m`. The MATLAB implementation uses base MATLAB functions. Both demos optimize the same objective and display/print the best candidate and fitness.

## Variants and alternatives

This folder implements the operators present in the supplied script and makes their parameters explicit. Common GA variations include roulette/rank selection, uniform or arithmetic crossover for real-valued genes, Gaussian or polynomial mutation, adaptive operator rates, island models, and multiobjective algorithms such as NSGA-II. They have different assumptions and are not interchangeable labels for this implementation.

MATLAB's `ga` function from Global Optimization Toolbox is a maintained toolbox implementation with additional options; see [MathWorks `ga`](https://www.mathworks.com/help/gads/ga.html). For Python, [DEAP](https://deap.readthedocs.io/) provides evolutionary algorithm building blocks, while [pymoo](https://pymoo.org/) includes single- and multiobjective evolutionary optimizers. The included pure implementations keep the mechanics visible for study.

## References

- D. E. Goldberg, *Genetic Algorithms in Search, Optimization, and Machine Learning*, Addison-Wesley, 1989.
- J. H. Holland, *Adaptation in Natural and Artificial Systems*, University of Michigan Press, 1975.
- MathWorks, [Genetic Algorithm (`ga`)](https://www.mathworks.com/help/gads/ga.html).
- F. A. Fortin et al., “DEAP: Evolutionary Algorithms Made Easy,” *Journal of Machine Learning Research*, 13, 2171–2175, 2012.
