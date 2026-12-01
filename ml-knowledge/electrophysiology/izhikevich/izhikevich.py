"""Izhikevich reduced spiking-neuron model and reproducible examples.

State variables use the conventional numerical scales (v in mV and t in ms).
The drive I is a model input; it is not assigned physical current units here.
"""
from dataclasses import dataclass
from typing import Callable, Union

import numpy as np

Current = Union[float, np.ndarray, Callable[[float], float]]


@dataclass(frozen=True)
class IzhikevichParameters:
    a: float
    b: float
    c: float
    d: float


def simulate(parameters: IzhikevichParameters, current: Current, duration_ms: float,
             dt_ms: float = 0.25, v0: float = -65.0, u0: float | None = None,
             threshold_mv: float = 30.0) -> dict[str, np.ndarray]:
    """Simulate one neuron using two half steps for v and one step for u.

    A threshold crossing is reported at 30 mV, followed by the model reset
    v <- c and u <- u+d. Array-valued current must have one value per sample.
    """
    if duration_ms <= 0 or dt_ms <= 0:
        raise ValueError("duration_ms and dt_ms must be positive")
    count = int(np.ceil(duration_ms / dt_ms))
    time = np.arange(count, dtype=float) * dt_ms
    p = parameters
    if callable(current):
        drive = np.asarray([current(float(t)) for t in time], dtype=float)
    else:
        drive = np.asarray(current, dtype=float)
        if drive.ndim == 0:
            drive = np.full(count, float(drive))
        if drive.shape != (count,):
            raise ValueError(f"current array must have shape ({count},)")
    v = float(v0)
    u = float(p.b * v if u0 is None else u0)
    voltage = np.empty(count)
    recovery = np.empty(count)
    spikes = []
    for i, t in enumerate(time):
        # Izhikevich's reference implementation uses two half steps for v.
        for _ in range(2):
            v += (dt_ms / 2.0) * (0.04 * v * v + 5.0 * v + 140.0 - u + drive[i])
        u += dt_ms * p.a * (p.b * v - u)
        if v >= threshold_mv:
            voltage[i] = threshold_mv
            spikes.append(t + dt_ms)
            v = p.c
            u += p.d
        else:
            voltage[i] = v
        recovery[i] = u
    return {"time_ms": time, "voltage_mv": voltage, "recovery": recovery,
            "current": drive, "spike_times_ms": np.asarray(spikes)}
