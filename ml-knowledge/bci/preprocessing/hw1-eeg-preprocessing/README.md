# BCI HW1: EEG Preprocessing and Small Laplacian

This project reviews the supplied report and MATLAB source listing for the first BCI simulation assignment. It turns the useful ideas into a documented, runnable MATLAB and Python example. The report cover page with the student number is omitted from the public PDF copy; all technical report pages are retained. The unmodified original remains with the user's local source files.

![Preprocessing results from BCI Competition IV Dataset 1, subject a, channel T8](figures/eeg_preprocessing_ds1a.png)

![Separate delta, theta, alpha/mu, beta, and low-gamma components](figures/eeg_frequency_bands_ds1a.png)

![Delta-band trace after anti-aliased resampling to 9 Hz](figures/delta_downsampled_ds1a.png)

![Local spatial contrast around Cz](figures/cz_small_laplacian_ds1a.png)

## Dataset and provenance

The supplied source names `BCICIV_calib_ds1a_100Hz.mat`. The official BCI Competition IV Dataset 1 contains continuous recordings from 59 EEG channels and calibration cue markers. The MATLAB variable `cnt` is `[time × channels]`, stored as `int16`; convert to microvolts with `0.1 × double(cnt)`. `nfo.fs`, `nfo.clab`, `nfo.xpos`, and `nfo.ypos` provide the sampling rate, channel labels, and electrode coordinates. The official 100 Hz release was low-pass filtered at 49 Hz before block-decimation of the 1000 Hz recording.

The dataset itself is not included in this repository. Download it from the official [BCI Competition IV dataset page](https://www.bbci.de/competition/iv/download/index.html) and place `BCICIV_calib_ds1a_100Hz.mat` beside the demo or pass its path to the script. Figures here were generated from the local calibration file, for visualization only; they are not classifier results.

## What the original files attempt

The report/source describe: inspecting channel 33 in time/frequency, low-pass filtering, attempting a 50 Hz mains rejection, decomposing EEG into frequency bands, downsampling the delta band, and a four-neighbor spatial contrast centered at channel 29. The code and the written descriptions disagree in several places; the corrections below are important for interpreting those plots.

## Corrections made

1. **Keep the true sample rate.** Resampling 100 Hz data to 120 Hz only interpolates the sampled signal; it cannot restore frequencies discarded before or during the original acquisition. Use the sampling rate from `nfo.fs` and construct time as `t[n] = n/fs`.
2. **Respect the dataset's 49 Hz low-pass.** The official 100 Hz release has already been anti-alias filtered at 49 Hz. A new 50 Hz low-pass is at the Nyquist boundary (`fs/2`) and is not a valid additional cutoff at this sample rate.
3. **Do not notch 50 Hz in the 100 Hz release.** 50 Hz is exactly its Nyquist frequency; a 49.9–50.1 Hz stop band is outside the representable digital spectrum. The original FFT mask also indexes bins as if `N/fs` were a bin count and does not preserve the negative-frequency conjugate symmetry required for a real-valued inverse FFT. If working with higher-rate raw data, design a proper notch/band-stop filter at the actual sample rate.
4. **Use actual array lengths.** The source hard-codes different values of `N` for signals derived from different rates and uses masks that do not consistently cover the full FFT. The replacement computes lengths and frequency axes from the data.
5. **Use filters for each band.** A frequency-domain mask needs correct positive and negative frequency bins, and abrupt rectangular masks can ring. The supplied replacement uses Butterworth filters in second-order sections (SOS), with forward–backward filtering for offline figures.
6. **Correct scale and descriptions.** `0.1 × double(cnt)` converts stored counts to µV. The report's figure/text labels around 0.1 Hz conflict with the code and describe a low-pass as if it removed frequencies above 0.1 Hz; do not treat that panel as a valid EEG band-pass result.
7. **Correct the local montage.** In this file's channel metadata, MATLAB channel 29 is `Cz`; the four surrounding positions are `C1`, `C2`, `FCz` (channel 13), and `CPz` (channel 45). The original code uses channel 14 (`FC2`) instead of `FCz`. The replacement resolves channels by label and computes `Cz − mean(C1,C2,FCz,CPz)`.
8. **Downsample only after band limitation.** For a 0.5–4 Hz delta signal, first apply the band-pass and then resample to 9 Hz. The new Nyquist frequency is 4.5 Hz, which leaves only a small transition margin; inspect the anti-alias response for analyses sensitive to the upper delta edge.

## Mathematical definitions

For `N` samples at sample rate `f_s`, sample `n` occurs at

$$
t_n = \frac{n}{f_s},\qquad n=0,1,\ldots,N-1.
$$

For the official 100 Hz data, convert the stored integer array `C` to microvolts by

$$
X_{\mu\mathrm{V}}[n,c] = 0.1\,C[n,c],\qquad f_s=100\;\mathrm{Hz}.
$$

The DFT frequency spacing is `Δf = f_s/N`, so bin `k` corresponds to

$$
f_k = \frac{k f_s}{N}.
$$

For an offline band-pass filter with response `H_b(e^{j\omega})`, forward–backward filtering has zero phase and effective magnitude response

$$
\left|H_{\mathrm{fb}}(e^{j\omega})\right| = \left|H_b(e^{j\omega})\right|^2.
$$

It doubles the effective order and can create edge transients; it is noncausal and unsuitable for a streaming BCI. For a common-average four-neighbor local contrast around channel `Cz`,

$$
L_{Cz}[n] = X_{Cz}[n] - \frac{1}{4}\left(X_{C1}[n]+X_{C2}[n]+X_{FCz}[n]+X_{CPz}[n]\right).
$$

This is a simple local spatial Laplacian approximation for the specified montage, not a general spherical-spline current-source-density estimate. If the neighbor weights are scaled by `λ`, the result becomes `X_Cz − λ mean(neighbors)`; for `λ ≠ 1`, label it a weighted spatial contrast rather than the standard average-reference Laplacian.

## Frequency bands used in the example

Band nomenclature varies by field and application. The demo declares these edges explicitly and limits the upper band to 45 Hz because the supplied 100 Hz release has a 49 Hz anti-alias low-pass:

| Band | Passband (Hz) |
|---|---:|
| Delta | 0.5–4 |
| Theta | 4–8 |
| Alpha / mu | 8–13 |
| Beta | 13–30 |
| Low gamma | 30–45 |

Motor-imagery BCI commonly studies sensorimotor mu and beta rhythms; this band decomposition alone is not a motor-imagery classifier. The example channel T8 is selected to mirror the original channel 33 analysis; it is not the standard sensorimotor focus. The spatial-contrast plot instead uses Cz and metadata-verified neighbors.

## Run the examples

### Python

Python 3.10+:

```bash
python -m pip install -r python/requirements.txt
python python/run_demo.py --data /path/to/BCICIV_calib_ds1a_100Hz.mat
```

The script writes figures into `figures/`. Reusable loading, filtering, band extraction, and local contrast functions are in [`python/bci_preprocessing.py`](python/bci_preprocessing.py).

### MATLAB

With Signal Processing Toolbox:

```matlab
run_demo("/path/to/BCICIV_calib_ds1a_100Hz.mat")
```

The implementation is in [`matlab/bci_preprocessing.m`](matlab/bci_preprocessing.m). Channel indices in MATLAB are one-based; Python indices are zero-based, but the demos select channels using labels to avoid off-by-one errors.

## Practical cautions

- Forward–backward filtering is for offline analysis. Online systems need causal filters and must account for their delay.
- Filter continuous data before epoching when appropriate; if filtering epochs, check boundary artifacts and discard contaminated edges.
- Do not use the test/evaluation data to tune filters, bands, channels, or model hyperparameters.
- A single-trace plot is not evidence that artifacts or line noise have been removed. Inspect raw traces, spectra/PSD, filter response, channel metadata, and boundary behavior.
- The dataset page requests the original dataset citation for publications. Cite B. Blankertz et al., “The non-invasive Berlin Brain–Computer Interface: Fast acquisition of effective performance in untrained subjects,” *NeuroImage*, 37(2), 539–550, 2007, as directed by the dataset documentation.

## Source files

- [`Report_public_copy.pdf`](references/Report_public_copy.pdf): technical report pages; identifying cover page omitted.
- [`Source_code_original.pdf`](references/Source_code_original.pdf)
- [`reference-notes.md`](references/reference-notes.md): source review, extracted code/report inconsistencies, and preservation note.

## References

- [Official BCI Competition IV Dataset 1 description](https://www.bbci.de/competition/iv/desc_1.html)
- [Official BCI Competition IV download area](https://www.bbci.de/competition/iv/download/index.html)
- [SciPy signal processing documentation](https://docs.scipy.org/doc/scipy/reference/signal.html)
- [MATLAB `resample` documentation](https://www.mathworks.com/help/signal/ref/resample.html)
- [MATLAB `filtfilt` documentation](https://www.mathworks.com/help/signal/ref/filtfilt.html)
