"""Reference and band-limited resampling demonstrations for BCI IV Dataset 1."""
from __future__ import annotations

import argparse
from pathlib import Path
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt, resample_poly
from math import gcd


def matlab_string(value) -> str:
    """Convert common MATLAB char/cell representations into a Python label."""
    arr = np.asarray(value)
    if arr.dtype.kind in "US":
        return "".join(str(v) for v in arr.ravel()).strip()
    if arr.size == 1 and arr.dtype == object:
        return matlab_string(arr.item())
    return "".join(chr(int(v)) for v in arr.ravel() if int(v) != 0).strip()


def read_dataset(path: Path):
    mat = loadmat(path, squeeze_me=True, struct_as_record=False)
    if "cnt" not in mat or "nfo" not in mat:
        raise ValueError("Expected BCI IV Dataset 1 MAT variables 'cnt' and 'nfo'.")
    cnt = np.asarray(mat["cnt"], dtype=np.float64)
    nfo = mat["nfo"]
    fs = float(np.asarray(nfo.fs).squeeze())
    labels = [matlab_string(x) for x in np.asarray(nfo.clab, dtype=object).ravel()]
    if cnt.ndim != 2 or cnt.shape[1] != len(labels):
        raise ValueError(f"Expected cnt [samples, channels], got {cnt.shape} for {len(labels)} labels.")
    return cnt * 0.1, fs, labels  # dataset count -> microvolts


def common_average_reference(samples_by_channels: np.ndarray) -> np.ndarray:
    """Subtract the per-sample mean across channels (not one recording scalar)."""
    if samples_by_channels.ndim != 2:
        raise ValueError("Expected [samples, channels] data.")
    return samples_by_channels - samples_by_channels.mean(axis=1, keepdims=True)


def named_channel_reference(samples_by_channels: np.ndarray, labels: list[str], reference: str):
    """Reference to an acquired, explicitly named channel."""
    if reference not in labels:
        raise ValueError(f"Reference channel {reference!r} is absent; available labels include {labels[:5]}.")
    return samples_by_channels - samples_by_channels[:, labels.index(reference), None]


def band_limited_resample(x: np.ndarray, fs: float, band: tuple[float, float], target_fs: float):
    """Offline bandpass then rational polyphase resampling, with a Nyquist guard."""
    low, high = band
    if not (0 < low < high < fs / 2):
        raise ValueError("Band edges must lie strictly inside the input Nyquist interval.")
    if target_fs <= 2 * high:
        raise ValueError(f"target_fs must exceed 2*{high:g} Hz to preserve this band with margin.")
    sos = butter(6, [low, high], btype="bandpass", fs=fs, output="sos")
    filtered = sosfiltfilt(sos, x, axis=0)
    ratio_num, ratio_den = int(round(target_fs)), int(round(fs))
    common = gcd(ratio_num, ratio_den)
    up, down = ratio_num // common, ratio_den // common
    y = resample_poly(filtered, up, down, axis=0)
    return y, filtered, up, down


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(os.environ.get("BCI_DATASET", "BCICIV_calib_ds1d_100Hz.mat")))
    parser.add_argument("--output", type=Path, default=Path("figures/generated"))
    args = parser.parse_args()
    if not args.data.is_file():
        raise SystemExit(f"Dataset not found: {args.data}. Download it from the official BCI IV site and pass --data.")
    args.output.mkdir(parents=True, exist_ok=True)

    eeg_uv, fs, labels = read_dataset(args.data)
    channel = "CCP1" if "CCP1" in labels else labels[0]
    idx = labels.index(channel)
    car = common_average_reference(eeg_uv)
    # Channel 24 (one-based) is CFC8 in the official labels, not a mastoid.
    cfc8 = named_channel_reference(eeg_uv, labels, "CFC8") if "CFC8" in labels else None
    nshow = min(eeg_uv.shape[0], int(5 * fs))
    t = np.arange(nshow) / fs

    fig, ax = plt.subplots(figsize=(12, 6), constrained_layout=True)
    ax.plot(t, eeg_uv[:nshow, idx], lw=0.85, label=f"{channel}, original reference")
    ax.plot(t, car[:nshow, idx], lw=0.85, label="True CAR")
    if cfc8 is not None:
        ax.plot(t, cfc8[:nshow, idx], lw=0.8, alpha=0.8, label="CFC8 reference (not mastoid)")
    ax.set(title=f"Reference choices — {channel}", xlabel="Time (s)", ylabel="Amplitude (µV)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, ncol=1)
    fig.savefig(args.output / "reference_comparison.png", dpi=180)
    plt.close(fig)

    x = eeg_uv[:, idx]
    config = [("Alpha (8–12 Hz)", (8.0, 12.0), 32.0, "alpha"), ("Beta (13–30 Hz)", (13.0, 30.0), 80.0, "beta")]
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), constrained_layout=True)
    for ax, (title, band, target_fs, slug) in zip(axes, config):
        y, filtered, up, down = band_limited_resample(x, fs, band, target_fs)
        duration = min(3.0, len(x) / fs, len(y) / target_fs)
        n0, n1 = int(duration * fs), int(duration * target_fs)
        ax.plot(np.arange(n0) / fs, filtered[:n0], lw=0.8, label=f"Band-limited at {fs:g} Hz")
        ax.plot(np.arange(n1) / target_fs, y[:n1], lw=1.1, alpha=0.8, label=f"Resampled at {target_fs:g} Hz ({up}/{down})")
        ax.set(title=f"{title}: band-limited before resampling", xlabel="Time (s)", ylabel="Amplitude (µV)")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
    fig.savefig(args.output / "band_limited_resampling.png", dpi=180)
    plt.close(fig)

    print(f"Loaded {eeg_uv.shape[0]} samples × {eeg_uv.shape[1]} channels at {fs:g} Hz; plotted {channel}.")
    print(f"Labels include channel 24: {labels[23] if len(labels) >= 24 else 'not available'}; no mastoid claim is made.")
    print(f"Figures written to {args.output.resolve()}")


if __name__ == "__main__":
    main()
