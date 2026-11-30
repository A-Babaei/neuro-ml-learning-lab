"""MUSIC pseudospectrum for a uniform linear sensor array."""
import numpy as np


def music_spectrum(X, n_sources, scan_angles, spacing_wavelengths=0.5):
    """Return normalized spectrum in dB and covariance eigenvalues.

    X is sensors-by-snapshots; angles are degrees; spacing is in wavelengths.
    Assumes spatially white noise and fewer sources than sensors.
    """
    X = np.asarray(X, dtype=complex)
    angles = np.asarray(scan_angles, dtype=float)
    if X.ndim != 2 or X.shape[1] == 0:
        raise ValueError("X must be a nonempty sensors-by-snapshots matrix")
    m, n = X.shape
    if not isinstance(n_sources, (int, np.integer)) or not 1 <= n_sources < m:
        raise ValueError("n_sources must be an integer in [1, n_sensors-1]")
    if angles.ndim != 1 or angles.size == 0 or spacing_wavelengths <= 0:
        raise ValueError("Provide scan angles and positive normalized spacing")
    R = X @ X.conj().T / n
    R = (R + R.conj().T) / 2
    vals, vecs = np.linalg.eigh(R)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order].real, vecs[:, order]
    En = vecs[:, n_sources:]
    m_idx = np.arange(m)[:, None]
    A = np.exp(-2j*np.pi*spacing_wavelengths*m_idx*np.sin(np.deg2rad(angles)))
    denom = np.sum(np.abs(En.conj().T @ A)**2, axis=0).real
    p = 1 / np.maximum(denom, np.finfo(float).tiny)
    return 10*np.log10(p/p.max()), vals
