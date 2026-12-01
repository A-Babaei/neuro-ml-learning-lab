# Review notes for the supplied PDFs

The source report and source listing were reviewed in full. `Report_public_copy.pdf` contains the report's technical pages; its cover page was omitted because it includes a student number. The unchanged original report remains in the user's local files. `Source_code_original.pdf` is preserved as supplied. This note summarizes the review of the report's text/figures and embedded MATLAB listing; it does not treat the assignment's description as an instruction to reproduce incorrect processing.

## Report and code cross-check

- The report identifies `BCICIV_calib_ds1a_100Hz.mat`, channel 33 for the temporal/frequency figures, and a five-band decomposition. The dataset metadata confirms channel 33 (MATLAB indexing) is `T8`; channel 29 is `Cz`.
- The report says the 100 Hz signal was first interpolated to 120 Hz. This does not create information above the original Nyquist limit. The official Dataset 1 100 Hz release has already been low-pass filtered at 49 Hz before decimation from 1000 Hz.
- The report describes a 50 Hz low-pass at a 120 Hz rate, while the provided listing mixes `freq=100`, a 120 Hz resampled signal, and `N` values copied from different versions. Frequency vectors and FFT masks therefore do not correspond to the signal being transformed.
- The 49.9–50.1 Hz FFT notch assignment is not valid for this 100 Hz dataset: 50 Hz is Nyquist and the two-sided FFT mask is neither constructed from `fftfreq` nor mirrored to preserve a real signal. The already-49 Hz-limited dataset should not be given this notch step.
- The narrative around the 0.1 Hz figure calls it a low-pass and interprets it inconsistently. A 0.1 Hz low-pass would retain near-DC drift and suppress EEG rhythms; it is not an EEG cleanup filter for the described analysis.
- Frequency masks are made with indices based on `N/fs`, then applied as if they were full-length `N`-element masks. In addition, the source frequency masks do not include corresponding negative-frequency bins. These are indexing and real-signal reconstruction errors, not cosmetic plotting issues.
- In the small Laplacian, the stated center electrode is `Cz`; the source neighbors are channels 28, 30, 45, and 14. Dataset metadata identifies these as C1, C2, CPz, and FC2. FC2 is not the symmetric fronto-central neighbor; FCz is channel 13 and is used in the corrected example. Electrode neighborhoods remain montage-dependent and should always be verified using labels and coordinates.
- The report's downsampling step is only defensible after band-limiting below the new Nyquist frequency. The replacement explicitly filters delta (0.5–4 Hz) before resampling to 9 Hz.
- The examples in this repository visualize preprocessing; they do not train or evaluate a classifier and must not be interpreted as evidence of BCI accuracy.

## Data handling

The raw dataset is deliberately not copied into the repository. The Python and MATLAB scripts load it by the path provided by the user. The example plots were generated locally from the calibration data and show only derived signal figures.
