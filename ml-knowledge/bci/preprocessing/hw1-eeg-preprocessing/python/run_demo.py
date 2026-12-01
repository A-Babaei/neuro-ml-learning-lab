"""Make data-derived plots for BCI Competition IV Dataset 1, subject a."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch

from bci_preprocessing import (
    band_signals, butter_sos_filter, downsample_after_bandpass,
    load_bciciv_mat, local_laplacian,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Path to BCICIV_calib_ds1a_100Hz.mat")
    parser.add_argument("--output", default=str(Path(__file__).parents[1] / "figures"))
    args = parser.parse_args()
    ds = load_bciciv_mat(args.data)
    x, fs, labels = ds["data_uv"], ds["fs_hz"], ds["channel_labels"]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    # Mirror the source report's channel 33, resolved from metadata (T8).
    target_label = "T8" if "T8" in labels else str(labels[32])
    target = x[:, int(np.flatnonzero(labels == target_label)[0])]
    filtered = butter_sos_filter(target, fs, (0.5, 45.0), "bandpass", order=4)
    bands = band_signals(target, fs)
    seconds = min(20.0, target.size / fs)
    n_show = int(seconds * fs)
    time_s = np.arange(n_show) / fs

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), constrained_layout=True)
    axes[0].plot(time_s, target[:n_show], color="#8a8f98", lw=.7, label="Unfiltered")
    axes[0].plot(time_s, filtered[:n_show], color="#1469a8", lw=.85, label="0.5–45 Hz")
    axes[0].set(title=f"Dataset 1a — {target_label}: raw counts converted to µV; first {seconds:g} s",
                xlabel="Time (s)", ylabel="Amplitude (µV)")
    axes[0].legend(frameon=False, ncol=2)
    axes[0].grid(alpha=.25)

    nperseg = min(int(4 * fs), target.size)
    f_raw, p_raw = welch(target, fs=fs, nperseg=nperseg)
    f_filt, p_filt = welch(filtered, fs=fs, nperseg=nperseg)
    axes[1].semilogy(f_raw, p_raw, color="#8a8f98", lw=1, label="Unfiltered")
    axes[1].semilogy(f_filt, p_filt, color="#1469a8", lw=1, label="0.5–45 Hz")
    axes[1].set(xlim=(0, fs / 2), title="Welch power spectral density",
                xlabel="Frequency (Hz)", ylabel="PSD (µV²/Hz)")
    axes[1].legend(frameon=False)
    axes[1].grid(alpha=.25, which="both")

    fig.savefig(output / "eeg_preprocessing_ds1a.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    band_fig, band_axes = plt.subplots(len(bands), 1, figsize=(12, 10), sharex=True,
                                       constrained_layout=True)
    for ax, (name, sig) in zip(band_axes, bands.items()):
        ax.plot(time_s, sig[:n_show], lw=.75, color="#1769aa")
        ax.set_ylabel("µV")
        ax.set_title(f"{name.replace('_', ' ').title()} band", loc="left", fontsize=10)
        ax.grid(alpha=.25)
    band_axes[-1].set_xlabel("Time (s)")
    band_fig.suptitle("Band-limited EEG components — T8", fontsize=14)
    band_fig.savefig(output / "eeg_frequency_bands_ds1a.png", dpi=180, bbox_inches="tight")
    plt.close(band_fig)

    delta_9hz = downsample_after_bandpass(bands["delta"], fs, 9.0)
    delta_t = np.arange(delta_9hz.shape[0]) / 9.0
    show_delta = delta_t <= seconds
    delta_fig, ax = plt.subplots(figsize=(12, 4), constrained_layout=True)
    ax.plot(time_s, bands["delta"][:n_show], color="#aeb4bb", lw=1, label="0.5–4 Hz at 100 Hz")
    ax.stem(delta_t[show_delta], delta_9hz[show_delta],
            linefmt="#1769aa", markerfmt="o", basefmt=" ", label="Resampled at 9 Hz")
    ax.set(title="Delta band after anti-aliased resampling", xlabel="Time (s)", ylabel="Amplitude (µV)")
    ax.legend(frameon=False)
    ax.grid(alpha=.25)
    delta_fig.savefig(output / "delta_downsampled_ds1a.png", dpi=180, bbox_inches="tight")
    plt.close(delta_fig)

    lap = local_laplacian(x, labels)
    lap_filtered = butter_sos_filter(lap, fs, (0.5, 40.0), "bandpass", order=4)
    fig, ax = plt.subplots(figsize=(12, 4), constrained_layout=True)
    ax.plot(time_s, lap[:n_show], color="#8a8f98", lw=.7, label="Cz − mean(neighbors)")
    ax.plot(time_s, lap_filtered[:n_show], color="#b13d71", lw=.9, label="After 0.5–40 Hz filter")
    ax.set(title="Local spatial contrast around Cz (C1, C2, FCz, CPz)",
           xlabel="Time (s)", ylabel="Amplitude (µV)")
    ax.legend(frameon=False)
    ax.grid(alpha=.25)
    fig.savefig(output / "cz_small_laplacian_ds1a.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Dataset: {x.shape[0]} samples × {x.shape[1]} channels at {fs:g} Hz")
    print(f"Saved figures to {output}")


if __name__ == "__main__":
    main()
