# EEG Preprocessing and ICA — BCI Competition IV Dataset 1 (HW2)

This module revisits a university assignment on EEG channel referencing, band-specific resampling, and independent component analysis (ICA). It preserves the educational context while correcting method and labeling errors in the submitted script. The supplied assignment report and source listing are in [`references/`](references/); the public report omits its student-identifying cover page.

> **Scope:** this is a reproducible teaching example, not a clinical pipeline or a claim that one ICA algorithm is universally best. Artifact-component decisions require inspection and, where possible, external channels and task-specific validation.

## Contents

- [`matlab/`](matlab/) — reference, band-limited resampling, and EEGLAB ICA examples.
- [`python/`](python/) — NumPy/SciPy preprocessing, MNE Infomax example, and a transparent SOBI implementation.
- [`figures/`](figures/) — plots produced from the local BCI Competition IV Dataset 1 calibration file.
- [`references/`](references/) — supplied HW2 report (public copy without the cover page), source-code document, and corrected transcription.
- [`MATHEMATICS.md`](MATHEMATICS.md) — notation and equations for each operation and ICA method.

## What the supplied materials contain

The report illustrates normalization, referencing, downsampling and ICA runs (extended Infomax, SOBI and `acsobiro`) in EEGLAB. The source listing loads the 100 Hz BCI Competition IV Dataset 1 calibration data, builds electrode-location metadata, and plots selected traces. The report provides useful screenshots but does not include a complete parameterized ICA artifact-rejection pipeline, component rejection list, or quantitative evaluation. Consequently, its visual comparisons do not support claims that a method is more accurate or universally superior.

### Corrections made

1. **The submitted “CAR” is not common-average reference.** It averages channel means over the whole recording, yielding one scalar, then subtracts that scalar from every sample. True instantaneous CAR subtracts the mean across channels separately at each sample.
2. **Channel 24 is not a mastoid.** Dataset metadata labels 1-based channel 24 `CFC8`; Dataset 1 has 59 EEG channels and does not provide mastoid electrodes. The code’s operation is therefore named *CFC8-referenced* in this module. Mastoids may only be referenced when real M1/M2 signals are present and identified by labels.
3. **The original plots use sample index while labeling it seconds.** These examples construct time as `sample_index / sampling_rate` and label voltage in microvolts.
4. **The original channel loop misses channel 55.** A loop over 55 through 59 is used when those channels are requested.
5. **The suggested 24 Hz Alpha and 60 Hz Beta sample rates are inadequate to preserve the stated bands.** Nyquist frequencies are 12 Hz and 30 Hz, respectively; the band edge would be at or beyond Nyquist. The examples use 32 Hz for 8–12 Hz Alpha and 80 Hz for 13–30 Hz Beta, after band-limiting and polyphase anti-alias resampling. These are illustrative choices; retain 100 Hz when the analysis requires the full available spectrum.
6. **Reference wording is explicit.** A mastoid reference cannot be reconstructed from a non-mastoid scalp electrode. The code will reject a requested mastoid label if the dataset does not contain it.

## Dataset and units

The example expects the official `BCICIV_calib_ds1d_100Hz.mat` file in a local data directory. It is not redistributed here. The official file contains continuous `cnt` with shape `[samples, channels]`, 59 EEG channels, channel labels and 2-D scalp positions in `nfo`, and a 100 Hz sampling rate. The integer samples represent 0.1 µV/count; the examples convert to µV using `0.1 * cnt`. The 100 Hz release was low-pass filtered at 49 Hz before decimation from the 1000 Hz recording. Do not treat it as unfiltered 1000 Hz data.

Set a local path with the `BCI_DATASET` environment variable or pass the `.mat` path to the scripts. Keep the dataset local and follow its licensing/competition terms.

## Methods and equations

See [`MATHEMATICS.md`](MATHEMATICS.md) for derivations, assumptions, and limitations. In brief:

- **Common average reference (CAR):** subtract the instantaneous across-channel mean at each sample.
- **Named-channel reference:** subtract an identified physical reference channel from every EEG channel. Here, `CFC8` is only a comparison example, not a mastoid.
- **Resampling:** band-limit to the scientifically intended band, then use an anti-alias polyphase resampler. A new sample rate must exceed twice the highest frequency to preserve, with practical transition-band margin.
- **Extended Infomax:** higher-order-statistics ICA that can model both sub-Gaussian and super-Gaussian sources. The MNE example calls its Infomax implementation with `extended=True`; the EEGLAB example calls `runica` with `extended=1`.
- **SOBI:** second-order blind identification, which estimates an unmixing transform by jointly diagonalizing lagged covariance matrices. It exploits temporal dependence and is not equivalent to Infomax.
- **`acsobiro`:** the supplied report refers to an EEGLAB algorithm/plugin option. Its exact implementation/version is not specified in the materials. Use the EEGLAB plugin’s own documentation and record the plugin version; this repository does not claim an equivalent Python implementation.

## Quick start

### Python

```bash
python -m pip install -r python/requirements.txt
python python/run_preprocessing.py --data /path/to/BCICIV_calib_ds1d_100Hz.mat --output figures/generated
```

Optional ICA support is in `python/run_ica_mne.py`; install MNE (listed as an optional dependency) and use only after reviewing the data rank, channel types, high-pass choice, and bad channels. The Python SOBI function is implemented in `python/sobi.py` and is a pedagogical implementation, not a drop-in replacement for every EEGLAB SOBI variant.

### MATLAB / EEGLAB

```matlab
addpath('path/to/eeglab');
run('matlab/hw2_preprocessing.m')
```

Set `BCI_DATASET` or edit the `dataFile` variable. The script uses core MATLAB Signal Processing Toolbox functions for the optional resampling section. `matlab/run_ica_eeglab.m` requires EEGLAB and its `runica` implementation. It saves results to a local output folder and never removes components automatically.

## Reproducibility and interpretation

- Record the dataset checksum, software/toolbox versions, channel labels, reference, bad-channel decisions, filter settings, resampling ratio, random seeds, and ICA parameters for a real study.
- Fit ICA on appropriately prepared continuous data. High-pass filtering can improve ICA conditioning, but preserve a copy of the signal with the desired low-frequency content for later application of the learned weights where needed.
- Use only EEG channels for ICA unless auxiliary channels have a deliberate role. Average reference and interpolated channels change rank; choose `n_components` using the effective rank and document it.
- ICA components are a statistical decomposition, not guaranteed single anatomical generators. A scalp map is a mixing-pattern projection, not source localization.
- Do not reject components solely because an automated label suggests “artifact.” Inspect time course, spectrum, scalp map and event behavior, ideally with EOG/ECG channels. Document every rejected component and compare before/after signals.
- Zero-phase filtering is offline and noncausal; it is not appropriate for a real-time BCI without redesign.
- No classification accuracy or method ranking is reported here: the source materials do not provide a controlled evaluation for those claims.

## Figures

The figures are generated from the local calibration file, not reconstructed from screenshots in the report. They document the exact channel/reference and rate choices made in this module.

| Figure | What it shows |
|---|---|
| [Reference comparison](figures/reference_comparison.png) | Raw, correctly computed CAR, and CFC8-referenced example for named channel CCP1. |
| [Band-limited resampling](figures/band_limited_resampling.png) | Alpha/Beta band-limited signals resampled to 32/80 Hz, with frequency response context. |

## References

1. BCI Competition IV, [Data Set 1 description](https://www.bbci.de/competition/iv/desc_1.html) and [download page](https://www.bbci.de/competition/iv/download/).
2. EEGLAB, [Run ICA tutorial](https://eeglab.org/tutorials/06_RejectArtifacts/RunICA.html).
3. MNE-Python, [`mne.preprocessing.ICA`](https://mne.tools/stable/generated/mne.preprocessing.ICA.html).
4. Belouchrani, A., Abed-Meraim, K., Cardoso, J.-F., & Moulines, E. (1997). A blind source separation technique using second-order statistics. *IEEE Transactions on Signal Processing*, 45(2), 434–444. [DOI: 10.1109/78.554307](https://doi.org/10.1109/78.554307).

## License and attribution

Repository-wide license terms apply to the code unless stated otherwise. The supplied assignment documents remain attributed to their original author and are included as educational source material; figures generated by the repository scripts are derived from the official dataset, which is not included.
