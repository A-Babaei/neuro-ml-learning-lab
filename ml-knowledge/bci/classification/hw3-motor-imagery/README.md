# Motor-Imagery EEG Classification — BCI Competition IV Dataset 1b (HW3)

This module analyzes the HW3 assignment and supplied MATLAB scripts for EEG preparation, trial-wise band-power/statistical features, SVM and KNN classification, ICA, CSP, and FBCSP. It includes a corrected reference pipeline and reproducible plots from the official Dataset 1b calibration file.

## Included materials

- [`python/`](python/) — complete Python pipeline with stratified out-of-fold SVM/KNN baselines, CSP/FBCSP, figures and metrics.
- [`matlab/`](matlab/) — MATLAB equivalents for data preparation, classical features, SVM/KNN, CSP, and filter-bank CSP.
- [`MATHEMATICS.md`](MATHEMATICS.md) — formulas and assumptions for features, classifiers, CSP/FBCSP and evaluation.
- [`figures/`](figures/) — outputs generated from the official local MAT file by the corrected pipeline.
- [`references/`](references/) — supplied HW3 report and source code, task statement image, and selected optimized source figures. The public PDF copy omits its student-identifying cover page.

## What the supplied assignment asks

The attached Persian exercise asks for signal preprocessing and frequency inspection; variance, kurtosis and Delta/Theta/Alpha/Beta feature extraction; feature-space visualization; comparison of SVM and KNN; feature and classifier selection; optional ICA-based artifact handling followed by repeated evaluation; and CSP/FBCSP comparison. These instructions are source material. The implementation and analysis below are the response to the user’s request.

## Dataset

The supplied scripts use `BCICIV_calib_ds1b_100Hz.mat`, the calibration recording for subject `b` of BCI Competition IV Dataset 1. The official MAT file has continuous `cnt` samples × channels, 59 EEG channels, marker positions `mrk.pos`, labels `mrk.y`, 100 Hz sampling rate, and channel labels in `nfo.clab`. Counts are 0.1 µV/count. The official 100 Hz release was anti-alias low-pass filtered at 49 Hz before decimation from 1000 Hz. The dataset itself is not included; download it from the official competition site and pass its local path.

The task is binary and the MAT markers are `+1` and `−1`. This repository preserves those values and documents class mapping from `nfo.classes` where available; do not infer physiological meaning from numeric sign alone.

## Analysis of the submitted scripts and results

The supplied files are useful explorations, but their printed **56% SVM accuracy** and shown confusion/ROC plots should be treated as unverified. The scripts mix several different processing paths, use labels in row-wise operations that assume each sample is a trial, and do not reliably preserve held-out data during feature construction. Examples include `signal(labels == 1, :)` on continuous samples, `csp` receiving feature tables rather than epoched EEG, `FBCSP` reshaping rows in a way that does not represent channels × time × trials, and incomplete or duplicated cross-validation loops. In some variants, scaling or ICA is performed before the split. These can invalidate the result or make it irreproducible.

The replacement pipeline:

1. Converts integer counts to µV and extracts 4-second epochs from marker positions using explicit bounds checks.
2. Applies a zero-phase 0.5–30 Hz bandpass separately within each epoch and computes true per-sample CAR across the chosen sensorimotor channels. The frequency bands and window are declared in one config block.
3. Computes variance, kurtosis and band power per trial/channel; creates scatter plots from the same feature definitions used for model comparisons.
4. Splits trials with stratified five-fold CV. All data-dependent transforms (standardization, CSP/FBCSP spatial filters) are fit on each training fold only.
5. Reports out-of-fold predictions for SVM and KNN, with confusion matrices, ROC curves and fold-wise scores. Hyperparameters are fixed for a transparent baseline, not optimized on the final evaluation folds.

### Recomputed baseline (seed 42, stratified 5-fold CV)

The generated results use all 200 valid epochs (100 per numeric class), the seven central channels C5/C3/C1/Cz/C2/C4/C6, 4-second cue-locked trials, a 0.5–30 Hz filter, instantaneous CAR and the fixed configurations in `python/run_hw3.py`.

| Features | Classifier | Mean accuracy | Fold SD |
|---|---:|---:|---:|
| Variance + kurtosis | SVM | 48.0% | 2.1 pp |
| Variance + kurtosis | KNN | 52.5% | 5.6 pp |
| Band power | SVM | 57.5% | 5.9 pp |
| Band power | KNN | 44.0% | 5.8 pp |
| All hand-crafted | SVM | 56.5% | 6.3 pp |
| All hand-crafted | KNN | 46.0% | 11.5 pp |
| CSP log-variance | SVM | 73.0% | 6.5 pp |
| CSP log-variance | KNN | 69.0% | 9.6 pp |
| Four-band FBCSP | SVM | 67.5% | 7.9 pp |
| Four-band FBCSP | KNN | 59.5% | 9.3 pp |

Under this one fixed pipeline, CSP + SVM has the highest observed fold mean among these configurations. This is a descriptive course baseline, not evidence that CSP/SVM is generally best: there is no nested model selection, repeated split, or independent session in this result. The old “56%” graphic happens to be close to the recomputed all-hand-crafted SVM baseline, but the original scripts do not establish that it came from this reproducible protocol.

### Important limits

- These are within-subject calibration-session results, not cross-session or cross-subject performance.
- A single 5-fold partition is a teaching baseline; for a final study use repeated/nested CV or a held-out session and report uncertainty.
- Filtering each epoch independently avoids mixing the samples of adjacent folds, but causes edge transients; inspect crop/window choices and consider a continuous-data workflow with fold-safe boundaries for a production analysis.
- The original report has qualitative plots and the supplied accuracy text, but no reproducible test protocol or trained model. The pipeline’s generated metrics are separate, re-computed results; they do not validate or reproduce the original 56% claim.
- ICA needs explicit component review and artifact evidence. The supplied scripts do not provide a reliable component rejection list or quantitative before/after validation. An optional EEGLAB workflow is included, but the default pipeline does not silently remove ICA components or claim an ICA improvement.

## Quick start

```bash
python -m pip install -r python/requirements.txt
python python/run_hw3.py --data /path/to/BCICIV_calib_ds1b_100Hz.mat --output figures/generated
```

The default execution writes figures, metrics JSON, and a CSV of out-of-fold predictions to the selected output directory. Set `--seed` to reproduce the fold assignment. Do not copy test-fold labels into preprocessing or feature selection.

For MATLAB, see [`matlab/run_hw3.m`](matlab/run_hw3.m); it requires MATLAB Signal Processing and Statistics and Machine Learning Toolboxes. `matlab/csp_trials.m` and `matlab/fbcsp_features.m` are standalone helpers. Optional `matlab/run_ica_eeglab.m` needs EEGLAB and stores fitted components without automatic rejection.

## Generated result figures

Figures in this module are regenerated from the original MAT file and corrected pipeline. Accuracy can differ from the supplied image because the epoching, feature definition, fold protocol and preprocessing are now explicit and leakage-aware.

| Figure | Purpose |
|---|---|
| [`preprocessing_example.png`](figures/generated/preprocessing_example.png) | Original, CAR and filtered example channel with seconds and µV units. |
| [`feature_spaces.png`](figures/generated/feature_spaces.png) | Alpha-vs-Beta and Delta-vs-Theta trial feature scatter. |
| [`classifier_comparison.png`](figures/generated/classifier_comparison.png) | Fold mean and spread for the fixed SVM/KNN feature baselines. |
| [`svm_confusion_roc.png`](figures/generated/svm_confusion_roc.png) | Out-of-fold confusion matrix and ROC curve. |
| [`csp_fbcsp_comparison.png`](figures/generated/csp_fbcsp_comparison.png) | Out-of-fold CSP/FBCSP comparisons with SVM/KNN. |

## References

1. BCI Competition IV, [Data Set 1 description](https://www.bbci.de/competition/iv/desc_1.html) and [download page](https://www.bbci.de/competition/iv/download/).
2. Blankertz, B., Tomioka, R., Lemm, S., Kawanabe, M., & Müller, K.-R. (2008). Optimizing spatial filters for robust EEG single-trial analysis. *IEEE Signal Processing Magazine*, 25(1), 41–56. [DOI: 10.1109/MSP.2008.4408441](https://doi.org/10.1109/MSP.2008.4408441).
3. Ang, K. K., Chin, Z. Y., Wang, C., Guan, C., & Zhang, H. (2012). Filter bank common spatial pattern algorithm on BCI Competition IV Datasets 2a and 2b. *Frontiers in Neuroscience*, 6, 39. [DOI: 10.3389/fnins.2012.00039](https://doi.org/10.3389/fnins.2012.00039).
4. scikit-learn, [`StratifiedKFold`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html), [`SVC`](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html), and [`KNeighborsClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html).

## License and attribution

Repository-wide license terms apply to original code. Supplied assignment documents, screenshots and scripts remain educational source materials. The dataset is not redistributed.
