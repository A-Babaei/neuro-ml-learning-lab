# Brain–Computer Interfaces (BCI)

This category collects course work and reproducible implementations for brain–computer interfaces, including EEG preparation, feature extraction, spatial filtering, and (as added) classification and evaluation workflows.

## Current material

- [EEG preprocessing and small Laplacian: HW1](preprocessing/hw1-eeg-preprocessing/README.md) — reviewed analysis of the supplied report and source listing, corrected MATLAB/Python pipelines, data-derived plots, and preserved PDFs.
- [EEG preprocessing, resampling, and ICA: HW2](preprocessing/hw2-eeg-preprocessing/README.md) — corrected referencing and sampling-rate claims, mathematical notes for extended Infomax/SOBI, and reproducible MATLAB/Python examples.
- [Motor-imagery features and classification: HW3](classification/hw3-motor-imagery/README.md) — trial-wise preprocessing, leakage-aware SVM/KNN/CSP/FBCSP baselines, analysis of supplied scripts/results, and corrected plots.

## Working principles

- Record the dataset version, subject/session, sample rate, units, channel labels, reference, and preprocessing decisions.
- Keep calibration/training labels out of test-time transformations. Fit data-dependent transforms using training data only.
- Make filter edges, order, phase behavior, and boundary handling explicit. Zero-phase filtering is an offline operation.
- Do not infer physiological meaning or classifier performance from a filtered trace alone.
- Verify electrode identities from the dataset metadata rather than relying on channel numbers from another montage.

## Dataset note

The HW1 example uses BCI Competition IV, Dataset 1, subject `a`, calibration data at 100 Hz. The official 100 Hz release is already low-pass filtered at 49 Hz before decimation from 1000 Hz, and `cnt` is stored as integer counts with 0.1 µV/count. The raw dataset is not redistributed here; see the linked official source in the HW1 guide.
