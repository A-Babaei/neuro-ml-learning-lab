"""BCI Competition IV Dataset 1 EEG loading and offline preprocessing tools."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, iirnotch, resample_poly, sosfiltfilt, tf2sos


DEFAULT_BANDS_HZ = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha_mu": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "low_gamma": (30.0, 45.0),
}


def load_bciciv_mat(path: str | Path) -> dict:
    """Load a BCI Competition IV Dataset 1 MATLAB file.

    The official ``cnt`` values are int16 counts at 0.1 microvolt/count.
    Returns signals as float64 microvolts, along with fs, channel labels,
    electrode coordinates, and cue markers where available.
    """
    mat = loadmat(path, squeeze_me=True, struct_as_record=False)
    if "cnt" not in mat or "nfo" not in mat:
        raise ValueError("Expected Dataset 1 MAT variables 'cnt' and 'nfo'.")
    nfo = mat["nfo"]
    counts = np.asarray(mat["cnt"])
    if counts.ndim != 2:
        raise ValueError(f"Expected cnt as [samples, channels], got {counts.shape}.")
    fs = float(np.asarray(nfo.fs).squeeze())
    labels = np.asarray(nfo.clab).astype(str).reshape(-1)
    if labels.size != counts.shape[1]:
        raise ValueError("Channel-label count does not match cnt columns.")
    return {
        "data_uv": counts.astype(np.float64) * 0.1,
        "fs_hz": fs,
        "channel_labels": labels,
        "xpos": np.asarray(nfo.xpos, dtype=float).reshape(-1),
        "ypos": np.asarray(nfo.ypos, dtype=float).reshape(-1),
        "markers": mat.get("mrk"),
    }


def _validate_band(band_hz: Iterable[float], fs_hz: float) -> tuple[float, float]:
    low, high = map(float, band_hz)
    if not (0 < low < high < fs_hz / 2):
        raise ValueError(f"Require 0 < low < high < Nyquist ({fs_hz/2:g} Hz).")
    return low, high


def butter_sos_filter(data: np.ndarray, fs_hz: float, band_hz: Iterable[float],
                      btype: str = "bandpass", order: int = 4) -> np.ndarray:
    """Apply an offline zero-phase Butterworth filter along the sample axis."""
    x = np.asarray(data, dtype=float)
    low, high = _validate_band(band_hz, fs_hz)
    if btype == "bandpass":
        critical = (low, high)
    elif btype == "lowpass":
        critical = high
    elif btype == "highpass":
        critical = low
    else:
        raise ValueError("btype must be 'bandpass', 'lowpass', or 'highpass'.")
    sos = butter(order, critical, btype=btype, fs=fs_hz, output="sos")
    return sosfiltfilt(sos, x, axis=0)


def band_signals(data_uv: np.ndarray, fs_hz: float,
                 bands_hz: dict[str, tuple[float, float]] | None = None,
                 order: int = 4) -> dict[str, np.ndarray]:
    """Return zero-phase filtered signals for each explicitly named band."""
    bands = DEFAULT_BANDS_HZ if bands_hz is None else bands_hz
    return {name: butter_sos_filter(data_uv, fs_hz, edges, "bandpass", order)
            for name, edges in bands.items()}


def local_laplacian(data_uv: np.ndarray, channel_labels: Iterable[str],
                    center: str = "Cz",
                    neighbors: Iterable[str] = ("C1", "C2", "FCz", "CPz"),
                    neighbor_weight: float = 1.0) -> np.ndarray:
    """Center electrode minus weighted mean of metadata-named neighbors."""
    labels = np.asarray(list(channel_labels), dtype=str)
    index = {name: i for i, name in enumerate(labels)}
    required = (center, *tuple(neighbors))
    missing = [name for name in required if name not in index]
    if missing:
        raise ValueError(f"Missing required channel labels: {missing}")
    neighbor_idx = [index[name] for name in required[1:]]
    x = np.asarray(data_uv, dtype=float)
    return x[:, index[center]] - neighbor_weight * np.mean(x[:, neighbor_idx], axis=1)


def notch_filter(data: np.ndarray, fs_hz: float, mains_hz: float = 50.0,
                 quality_factor: float = 30.0) -> np.ndarray:
    """Offline notch filter; rejects frequencies at/above Nyquist explicitly."""
    if mains_hz >= fs_hz / 2:
        raise ValueError("Mains frequency must be below Nyquist; this dataset's 100 Hz release cannot resolve 50 Hz.")
    b, a = iirnotch(mains_hz, quality_factor, fs=fs_hz)
    return sosfiltfilt(tf2sos(b, a), np.asarray(data, dtype=float), axis=0)


def downsample_after_bandpass(data: np.ndarray, source_fs_hz: float,
                              target_fs_hz: float) -> np.ndarray:
    """Rational polyphase resampling after the caller has band-limited data."""
    if target_fs_hz <= 0 or target_fs_hz > source_fs_hz:
        raise ValueError("target_fs_hz must be positive and no greater than source_fs_hz.")
    from fractions import Fraction
    ratio = Fraction(target_fs_hz / source_fs_hz).limit_denominator(10000)
    return resample_poly(data, ratio.numerator, ratio.denominator, axis=0)
