# Izhikevich Neuron Model

This section presents a reproducible single-neuron implementation of the reduced Izhikevich model. It includes equations, parameter examples, MATLAB and Python code, generated results, and the original source material supplied for this repository.

![Representative tonic-spiking, chattering, and resonator responses](figures/izhikevich_firing_patterns.png)

## Contents

- [`izhikevich.py`](izhikevich.py) and [`izhikevich_simulate.m`](izhikevich_simulate.m): model implementations.
- [`run_demo.py`](run_demo.py) and [`run_demo.m`](run_demo.m): reproduce the plotted examples.
- [`figures/`](figures/): generated result figures.
- [`references/`](references/): unmodified original MATLAB, text, Word, FIG, and PNG materials.

## Model and equations

The model has a membrane-voltage-like state `v(t)` and a recovery state `u(t)`. Their continuous-time dynamics are

$$
\begin{aligned}
\frac{dv}{dt} &= 0.04v^2 + 5v + 140 - u + I(t),\\[4pt]
\frac{du}{dt} &= a\bigl(bv-u\bigr).
\end{aligned}
$$

Here, the overdot-free derivatives are with respect to time `t` (conventionally in milliseconds). When the voltage reaches the spike cutoff, apply the discrete reset:

$$
\text{if } v \ge v_{\mathrm{peak}}=30\,\mathrm{mV},
\qquad
\begin{cases}
v \leftarrow c,\\
u \leftarrow u+d.
\end{cases}
$$

The reset is part of the model definition: the differential equations describe the trajectory between spikes, while the threshold condition and reset describe the spike event. The model does not resolve the action-potential upstroke and downstroke.

Here `a` sets the recovery time scale; `b` describes coupling between voltage and recovery; `c` is the post-spike voltage reset; and `d` is the recovery increment after a spike. `I(t)` is an externally supplied model drive. Although time is conventionally given in ms and voltage uses an mV-like scale, the input is not automatically a calibrated pA current. Its physical units depend on the chosen model scaling. The numerical coefficients in the voltage equation assume the standard model scaling, so changing units requires transforming the coefficients as well.

The spike cutoff is a numerical event rule, not a resolved action-potential waveform. The model is phenomenological and computationally compact; `u` summarizes recovery effects and is not an explicit potassium channel gate. It does not by itself represent dendrites, spatial propagation, synapses, or ion-channel currents in the Hodgkin–Huxley sense.

## Example parameter sets

These are representative parameter combinations from the Izhikevich model literature. The response still depends on initial state, input waveform, time step, and integration details.

| Behavior | `a` | `b` | `c` | `d` | Demonstration |
|---|---:|---:|---:|---:|---|
| Regular / tonic spiking (RS-like) | 0.02 | 0.20 | -65 | 6 | Constant drive `I=14` |
| Chattering (CH-like) | 0.02 | 0.20 | -50 | 2 | Constant drive `I=15` |
| Resonator (RZ-like) | 0.10 | 0.26 | -65 | 2 | Brief subthreshold pulse from a resting state |
| Intrinsically bursting (IB-like) | 0.02 | 0.20 | -55 | 4 | Common reference set; choose drive to elicit bursts |
| Fast spiking (FS-like) | 0.10 | 0.20 | -65 | 2 | Common reference set; choose drive to elicit repetitive firing |

The demo intentionally corrects a label in the supplied script: its `a=0.02, b=0.2, c=-50, d=2` case is the **chattering** parameter set, not the canonical intrinsically bursting set. The resonator demonstration begins at the zero-input equilibrium `v=-62.5`, `u=bv`; the brief pulse elicits a subthreshold damped response rather than an unexplained isolated transient spike.

## Numerical method and implementation notes

The original script uses forward Euler with a 0.25 ms step and records the post-step voltage. That can step past the 30 mV cutoff, producing displayed values far above the model's nominal spike cutoff. The implementations here follow the original reference-code convention more closely: two half-steps for `v` per time step, one full step for `u`, then record the spike at the 30 mV cutoff and apply the reset for the next update. This makes the plotted spike tops readable and prevents Euler overshoot from being mistaken for a modeled spike shape.

This is a fixed-step educational implementation, not a high-precision solver. Reduce `dt_ms` and check convergence when quantitative timing or parameter estimation matters. The samples are at `0, dt, ...` up to but excluding the requested duration; event times are reported at the end of the step where the cutoff was crossed.

## Run

### Python

Install Python 3.10+ and the listed packages:

```bash
python -m pip install -r requirements.txt
python run_demo.py
```

The script writes `figures/izhikevich_firing_patterns.png` and opens the plot. `simulate()` accepts a scalar drive, a per-sample NumPy array, or a function of time and returns voltage, recovery, drive, time, and spike times.

### MATLAB

Open this directory in MATLAB and run:

```matlab
run_demo
```

`izhikevich_simulate` returns a structure with time, voltage, recovery, input, and spike times. The demo exports a MATLAB-rendered PNG into `figures/`.

## Reading the supplied references

The original code, notes, Word document, MATLAB FIG, and images are preserved in [`references/`](references/). The notes correctly state the differential equations and reset rule, but assign pA to `I` without a demonstrated calibration; this guide therefore calls it model drive. The original MATLAB plot labels the `c=-50,d=2` trace “Bursting”; the corrected classification here is chattering. The supplied circuit illustrations show a conductance-based membrane circuit and are useful as general electrophysiology context, but they are not circuit diagrams of this reduced two-state model.

The model equations and canonical integration example follow E. M. Izhikevich, “Simple Model of Spiking Neurons,” *IEEE Transactions on Neural Networks*, 14(6), 1569–1572 (2003), [author-hosted paper](https://www.izhikevich.org/publications/spikes.pdf).

## License and attribution

The original files are retained as user-provided study materials. The new implementation and explanatory text are provided for educational use; see the repository-level license and file attribution notices before reuse.

