"""Generate the documented tonic-spiking, chattering, and resonator examples."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from izhikevich import IzhikevichParameters, simulate


def main() -> None:
    dt, duration = 0.25, 200.0
    t = np.arange(int(np.ceil(duration / dt))) * dt
    cases = [
        ("Tonic spiking", IzhikevichParameters(.02, .2, -65, 6),
         np.full(t.size, 14.0), -65.0),
        ("Chattering", IzhikevichParameters(.02, .2, -50, 2),
         np.full(t.size, 15.0), -65.0),
        ("Resonator: damped response", IzhikevichParameters(.1, .26, -65, 2),
         np.where((t >= 10) & (t < 11), 0.5, 0.0), -62.5),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, constrained_layout=True)
    for ax, (title, params, drive, v0) in zip(axes, cases):
        result = simulate(params, drive, duration, dt, v0=v0)
        ax.plot(result["time_ms"], result["voltage_mv"], color="#1769aa", lw=1.35)
        ax.set_title(f"{title}  |  {len(result['spike_times_ms'])} spikes")
        ax.set_ylabel("Membrane potential (mV)")
        ax.grid(True, alpha=.25)
    axes[-1].set_xlabel("Time (ms)")
    fig.suptitle("Izhikevich neuron: representative firing dynamics", fontsize=15)
    out = Path(__file__).parent / "figures" / "izhikevich_firing_patterns.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    print(f"Saved {out}")
    plt.show()


if __name__ == "__main__":
    main()
