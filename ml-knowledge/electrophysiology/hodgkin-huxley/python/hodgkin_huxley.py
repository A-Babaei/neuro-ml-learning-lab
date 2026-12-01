"""Classical single-compartment Hodgkin-Huxley squid-axon model.

State order is [V, m, h, n]. Voltage is mV, time ms, current density
uA/cm^2, capacitance uF/cm^2, conductance mS/cm^2, and rates ms^-1.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp


@dataclass(frozen=True)
class HHParameters:
    cm: float = 1.0
    g_na: float = 120.0
    g_k: float = 36.0
    g_l: float = 0.3
    e_na: float = 50.0
    e_k: float = -77.0
    e_l: float = -54.387


def _vtrap(x, scale):
    """Evaluate x/(1-exp(-x/scale)) stably at x=0."""
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    near = np.abs(x) < 1e-7
    out[near] = scale * (1.0 + x[near] / (2*scale))
    out[~near] = x[~near] / (-np.expm1(-x[~near] / scale))
    return out.item() if out.ndim == 0 else out


def gate_rates(voltage):
    """Return alpha/beta rates (ms^-1) for canonical absolute-mV convention."""
    v = np.asarray(voltage, dtype=float)
    a_n = 0.01 * _vtrap(v + 55.0, 10.0)
    b_n = 0.125 * np.exp(-(v + 65.0) / 80.0)
    a_m = 0.1 * _vtrap(v + 40.0, 10.0)
    b_m = 4.0 * np.exp(-(v + 65.0) / 18.0)
    a_h = 0.07 * np.exp(-(v + 65.0) / 20.0)
    b_h = 1.0 / (1.0 + np.exp(-(v + 35.0) / 10.0))
    return a_m, b_m, a_h, b_h, a_n, b_n


def steady_state_gates(voltage):
    """Steady-state activation/inactivation gates [m_inf, h_inf, n_inf]."""
    a_m, b_m, a_h, b_h, a_n, b_n = gate_rates(voltage)
    return np.array([a_m/(a_m+b_m), a_h/(a_h+b_h), a_n/(a_n+b_n)])


def ionic_currents(state, parameters=HHParameters()):
    """Return outward-positive Na, K, and leak current densities."""
    v, m, h, n = np.asarray(state, dtype=float)
    p = parameters
    return np.array([
        p.g_na * m**3 * h * (v-p.e_na),
        p.g_k * n**4 * (v-p.e_k),
        p.g_l * (v-p.e_l),
    ])


def hh_rhs(time, state, parameters=HHParameters(), current=0.0):
    """Right-hand side d[V,m,h,n]/dt for a specified injected current."""
    v, m, h, n = np.asarray(state, dtype=float)
    a_m, b_m, a_h, b_h, a_n, b_n = gate_rates(v)
    i_na, i_k, i_l = ionic_currents(state, parameters)
    dv = (float(current) - i_na - i_k - i_l) / parameters.cm
    return np.array([dv, a_m*(1-m)-b_m*m, a_h*(1-h)-b_h*h, a_n*(1-n)-b_n*n])


def _time_grid(t_stop, dt, pulse_start, pulse_end):
    if not np.isfinite(t_stop) or t_stop <= 0 or not np.isfinite(dt) or dt <= 0:
        raise ValueError("t_stop and dt must be finite and positive")
    base = np.arange(0.0, t_stop, dt)
    return np.unique(np.concatenate((base, [0.0, t_stop, pulse_start, pulse_end])))


def simulate_hh(t_stop=50.0, dt=0.01, pulse_start=10.0, pulse_end=20.0,
                pulse_amplitude=10.0, parameters=HHParameters(),
                solver="solve_ivp", rtol=1e-8, atol=1e-10):
    """Simulate a square-current pulse using SciPy or explicit fixed-step RK4.

    The pulse is applied on [pulse_start, pulse_end). Integration is split at
    pulse edges so the solver never steps across a current discontinuity.
    Returns a dict containing time, state, stimulus, and ionic currents.
    """
    if not (0 <= pulse_start <= pulse_end <= t_stop):
        raise ValueError("Require 0 <= pulse_start <= pulse_end <= t_stop")
    if solver not in {"solve_ivp", "rk4"}:
        raise ValueError("solver must be 'solve_ivp' or 'rk4'")
    time = _time_grid(t_stop, dt, pulse_start, pulse_end)
    v0 = -65.0
    m0, h0, n0 = steady_state_gates(v0)
    y = np.array([v0, m0, h0, n0])
    states = np.empty((time.size, 4))
    states[0] = y

    if solver == "rk4":
        for k in range(time.size-1):
            left, right = time[k], time[k+1]
            current = pulse_amplitude if pulse_start <= (left+right)/2 < pulse_end else 0.0
            step = right-left
            f = lambda s: hh_rhs(0.0, s, parameters, current)
            k1 = f(y)
            k2 = f(y + 0.5*step*k1)
            k3 = f(y + 0.5*step*k2)
            k4 = f(y + step*k3)
            y = y + step*(k1 + 2*k2 + 2*k3 + k4)/6
            states[k+1] = y
    else:
        boundaries = np.unique([0.0, pulse_start, pulse_end, t_stop])
        for left, right in zip(boundaries[:-1], boundaries[1:]):
            if right <= left:
                continue
            idx = np.flatnonzero((time > left) & (time <= right))
            current = pulse_amplitude if pulse_start <= (left+right)/2 < pulse_end else 0.0
            result = solve_ivp(lambda t, s: hh_rhs(t, s, parameters, current),
                               (left, right), y, method="RK45", t_eval=time[idx],
                               max_step=dt, rtol=rtol, atol=atol)
            if not result.success:
                raise RuntimeError(result.message)
            states[idx] = result.y.T
            y = result.y[:, -1]

    stimulus = pulse_amplitude*((time >= pulse_start) & (time < pulse_end))
    currents = np.stack([ionic_currents(s, parameters) for s in states])
    return {"time": time, "state": states, "stimulus": stimulus,
            "i_na": currents[:, 0], "i_k": currents[:, 1], "i_l": currents[:, 2],
            "parameters": parameters, "solver": solver}
