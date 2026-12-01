"""Optional Extended Infomax example using MNE-Python.

This fits ICA but deliberately does not auto-label or reject components.
Inspect maps, time courses, spectra and auxiliary channels before exclusion.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import os
import numpy as np
from scipy.io import loadmat
import mne
from mne.preprocessing import ICA


def _label(x):
    a = np.asarray(x)
    if a.dtype.kind in "US":
        return "".join(map(str, a.ravel())).strip()
    if a.size == 1 and a.dtype == object:
        return _label(a.item())
    return "".join(chr(int(v)) for v in a.ravel() if int(v)).strip()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path(os.environ.get("BCI_DATASET", "BCICIV_calib_ds1d_100Hz.mat")))
    p.add_argument("--out", type=Path, default=Path("ica-output"))
    p.add_argument("--n-components", type=int, default=None, help="Set after checking the effective data rank.")
    args = p.parse_args()
    mat = loadmat(args.data, squeeze_me=True, struct_as_record=False)
    X = np.asarray(mat["cnt"], dtype=float).T * 0.1  # channels × samples, µV
    fs = float(np.asarray(mat["nfo"].fs).squeeze())
    labels = [_label(v) for v in np.asarray(mat["nfo"].clab, dtype=object).ravel()]
    info = mne.create_info(labels, fs, ch_types=["eeg"] * len(labels))
    raw = mne.io.RawArray(X * 1e-6, info, verbose="ERROR")  # MNE SI unit: volts
    raw.set_montage("standard_1005", on_missing="ignore", verbose="ERROR")
    # Copy before ICA. A modest high-pass is common for fitting ICA, but is a
    # study choice; do not overwrite the signal intended for low-frequency analysis.
    fit = raw.copy().filter(l_freq=1.0, h_freq=None, picks="eeg", verbose="ERROR")
    rank = mne.compute_rank(fit, picks="eeg", verbose="ERROR")["eeg"]
    n_components = args.n_components if args.n_components is not None else rank
    if n_components > rank:
        raise SystemExit(f"Requested n_components={n_components} exceeds estimated rank={rank}.")
    ica = ICA(n_components=n_components, method="infomax", fit_params={"extended": True}, random_state=42, max_iter="auto")
    ica.fit(fit, picks="eeg", verbose="ERROR")
    args.out.mkdir(parents=True, exist_ok=True)
    ica.save(args.out / "extended-infomax-ica.fif", overwrite=True)
    print(f"Fitted extended Infomax to {len(labels)} EEG channels; estimated rank={rank}; components={n_components}.")
    print(f"Saved weights only. No component was rejected. Inspect with: ica.plot_components(); ica.plot_sources(fit)")


if __name__ == "__main__":
    main()
