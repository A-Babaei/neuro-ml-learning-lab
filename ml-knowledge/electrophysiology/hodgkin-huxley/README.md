# Hodgkin–Huxley Model

This example simulates action-potential generation in the classical single-compartment Hodgkin–Huxley squid-axon model. It includes a corrected MATLAB implementation, a matching Python implementation, adaptive ODE solvers, a transparent fixed-step RK4 option, the governing equations, and the original course materials.

## Review of the supplied materials

The text notes describe the standard membrane-current balance and gate equations. The supplied MATLAB file, however, has three voltage-rate expressions that do not match the canonical absolute-voltage convention: its `alpha_n` and `alpha_m` expressions use inconsistent voltage offsets, and its `beta_h` exponential includes an extra `3.5` offset. At −65 mV the canonical resting gates are approximately $m=0.0529$, $h=0.5961$, and $n=0.3177$; the source's rate expressions instead imply approximately $m=0.0084$, $h=0.979$, and $n=0.20$. The supplied HH.png trace consequently shows only a small depolarization rather than the expected action potential for the stated stimulus.

The original loop also advances the gates before computing ionic currents, combining updated gates with the old voltage within one step. The stimulus indices `1000:2000` happen to map approximately to 9.99–19.99 ms for `dt=0.01 ms`, but the inputs are indices rather than explicit times. The maintained code instead defines the pulse directly in milliseconds, derives resting gates from the rate equations, handles rate-function removable singularities, and uses consistent coupled ODE integration. Your `.m`, `.txt`, `.docx`, and four supplied images remain in `references/` unchanged.

The supplied notes also describe the model as explaining action-potential propagation. The four-state model here describes voltage and gating dynamics in one isopotential membrane compartment; spatial propagation requires adding cable/axial-current dynamics or coupling multiple compartments.

![Equivalent membrane circuit from the supplied course figure](references/Hodgkin-Huxley-model_original.png)

## Governing equations

The voltage convention is absolute membrane potential in mV. Ionic currents are defined positive outward:

$$
C_m\frac{dV}{dt}=I_{\mathrm{app}}-I_{\mathrm{Na}}-I_{\mathrm{K}}-I_{\mathrm{L}},
$$

$$
I_{\mathrm{Na}}=\bar g_{\mathrm{Na}}m^3h(V-E_{\mathrm{Na}}),\quad
I_{\mathrm{K}}=\bar g_{\mathrm{K}}n^4(V-E_{\mathrm{K}}),\quad
I_{\mathrm{L}}=g_{\mathrm{L}}(V-E_{\mathrm{L}}).
$$

The sodium activation gate is $m$, sodium inactivation is $h$, and potassium activation is $n$. Each gate follows first-order voltage-dependent kinetics:

$$
\frac{dx}{dt}=\alpha_x(V)(1-x)-\beta_x(V)x,
\qquad x\in\{m,h,n\}.
$$

For the classical squid-axon parameterization, the rates (in ms$^{-1}$) are

$$
\begin{aligned}
\alpha_m(V)&=0.1\frac{V+40}{1-e^{-(V+40)/10}}, &
\beta_m(V)&=4e^{-(V+65)/18},\\
\alpha_h(V)&=0.07e^{-(V+65)/20}, &
\beta_h(V)&=\frac{1}{1+e^{-(V+35)/10}},\\
\alpha_n(V)&=0.01\frac{V+55}{1-e^{-(V+55)/10}}, &
\beta_n(V)&=0.125e^{-(V+65)/80}.
\end{aligned}
$$

At $V=-40$ mV, the removable limit for $\alpha_m$ is $1$ ms$^{-1}$; at $V=-55$ mV, the limit for $\alpha_n$ is $0.1$ ms$^{-1}$. Implementations use a numerically stable `expm1`-based expression at these points. The state order in both code versions is $[V,m,h,n]$.

Unless specified otherwise, parameters are the classic values at 6.3 °C: $C_m=1$ µF/cm$^2$, $\bar g_{Na}=120$ mS/cm$^2$, $\bar g_K=36$ mS/cm$^2$, $g_L=0.3$ mS/cm$^2$, $E_{Na}=50$ mV, $E_K=-77$ mV, and $E_L=-54.387$ mV. Current density is in µA/cm$^2$. The temperature and units are part of the model parameterization; other temperatures require appropriate rate scaling and/or a different parameter set.

## Reproducible result

The included demo applies a 10 µA/cm$^2$ square pulse from 10 ms inclusive to 20 ms exclusive, then returns to zero current. It begins at −65 mV with gates initialized to their steady-state values for that voltage. The figure shows membrane voltage, outward-positive channel currents, and gate trajectories. It also compares SciPy's adaptive RK45 solution with fixed-step classical RK4 at 0.01 ms; close agreement for this run supports the selected step size but is not a universal error guarantee.

![Hodgkin–Huxley action potential, ionic currents, and gating variables](assets/hh_action_potential.png)

## Implementations

| Purpose | MATLAB | Python |
| --- | --- | --- |
| Parameters, rates, and ODE | `matlab/hh_parameters.m`, `hh_rates.m`, `hh_rhs.m` | `python/hodgkin_huxley.py` |
| Simulation with standard solver | `hh_simulate(...,'ode15s')` or `'ode45'` | `simulate_hh(...,solver='solve_ivp')` using SciPy `solve_ivp` |
| Fixed-step method for study | `hh_simulate(...,'rk4')` | `simulate_hh(...,solver='rk4')` |
| Result figure | `matlab/run_demo.m` | `python/run_demo.py` |

The Python demo requires Python 3.10 or later. Install its packages and run it from this directory:

```bash
python -m pip install -r python/requirements.txt
python python/run_demo.py
```

In MATLAB, change to this directory and run `matlab/run_demo.m`. The MATLAB demo uses base MATLAB ODE solvers and exports `assets/hh_action_potential_matlab.png`. The two solvers split integration at pulse edges so their steps do not straddle the injected-current discontinuities.

## Scope and interpretation

This conductance-based model captures fast sodium activation/inactivation and delayed potassium activation in the squid giant axon. It is a canonical mechanistic model, not a universal neuron model. It omits many channels, ion concentration dynamics, morphology, synapses, stochastic channel noise, and temperature-specific differences beyond its fixed classical parameter set. Do not interpret one simulated trace as a fit to a biological recording without matching the preparation, units, stimulation, and parameterization.

## References

- A. L. Hodgkin and A. F. Huxley, “A quantitative description of membrane current and its application to conduction and excitation in nerve,” *The Journal of Physiology*, 117(4), 500–544, 1952. [Original paper](https://doi.org/10.1113/jphysiol.1952.sp004764).
- Physiome Model Repository, [Hodgkin–Huxley 1952 CellML model](https://models.physiomeproject.org/workspace/hodgkin_huxley_1952).
- SciPy, [`scipy.integrate.solve_ivp`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html).
