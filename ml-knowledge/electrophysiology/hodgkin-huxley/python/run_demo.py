"""Generate canonical Hodgkin-Huxley traces and compare integrators."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from hodgkin_huxley import simulate_hh


def main():
    result = simulate_hh(t_stop=50, dt=0.01, pulse_start=10, pulse_end=20,
                         pulse_amplitude=10, solver="solve_ivp")
    rk4 = simulate_hh(t_stop=50, dt=0.01, pulse_start=10, pulse_end=20,
                      pulse_amplitude=10, solver="rk4")
    t, s = result["time"], result["state"]
    max_difference = np.max(np.abs(s[:, 0] - rk4["state"][:, 0]))
    peak = np.max(s[:, 0])

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 12})
    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True, constrained_layout=True)
    axes[0].plot(t, s[:, 0], color="#1558a6", linewidth=1.8, label="Membrane voltage")
    ax_current = axes[0].twinx()
    ax_current.fill_between(t, 0, result["stimulus"], color="#df8b35", alpha=0.22,
                            step="post", label="Injected current")
    axes[0].set(ylabel="Voltage (mV)", title="Classical Hodgkin–Huxley Action Potential")
    ax_current.set_ylabel("Current density (µA/cm²)")
    axes[0].grid(True, alpha=0.25)
    handles1, labels1 = axes[0].get_legend_handles_labels()
    handles2, labels2 = ax_current.get_legend_handles_labels()
    axes[0].legend(handles1+handles2, labels1+labels2, loc="upper right", frameon=False)

    axes[1].plot(t, result["i_na"], label="$I_{Na}$", color="#c9433d", linewidth=1.4)
    axes[1].plot(t, result["i_k"], label="$I_K$", color="#32845a", linewidth=1.4)
    axes[1].plot(t, result["i_l"], label="$I_L$", color="#7656a4", linewidth=1.4)
    axes[1].axhline(0, color="#444444", linewidth=0.7)
    axes[1].set(ylabel="Current density (µA/cm²)", title="Outward-Positive Ionic Currents")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(ncol=3, loc="upper right", frameon=False)

    axes[2].plot(t, s[:, 1], label="$m$ (Na activation)", color="#c9433d")
    axes[2].plot(t, s[:, 2], label="$h$ (Na inactivation)", color="#7656a4")
    axes[2].plot(t, s[:, 3], label="$n$ (K activation)", color="#32845a")
    axes[2].set(xlabel="Time (ms)", ylabel="Gate value", ylim=(-0.03, 1.03),
                title="Voltage-Dependent Gating Variables")
    axes[2].grid(True, alpha=0.25)
    axes[2].legend(ncol=3, loc="upper right", frameon=False)

    out = Path(__file__).resolve().parents[1] / "assets" / "hh_action_potential.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    print(f"Peak membrane voltage: {peak:.3f} mV")
    print(f"Max |adaptive RK45 - fixed-step RK4| voltage difference: {max_difference:.3g} mV")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
