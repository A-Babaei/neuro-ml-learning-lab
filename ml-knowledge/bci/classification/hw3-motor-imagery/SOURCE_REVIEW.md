# Review of the supplied HW3 files

This note separates source-material statements/results from corrections made in this module.

## Task statement in `EX 3.png`

The attached Persian exercise asks for (1) preprocessing and a frequency-domain review, including whether normalization is needed; (2) variance, kurtosis and Delta/Theta/Alpha/Beta features with scatter plots; (3) two-class classification and comparison of SVM with KNN; (4–5) selection of a feature family and classifier; (6) ICA-based artifact handling followed by repeated feature/classification evaluation; and (7) CSP/FBCSP comparison. These are instructions inside the source document, not additional user directions. The implementation documented in the module is our answer to the user’s repository request.

## Source-script issues

- `PreProcessing.m` loads a filename containing a Persian character (`...ds1ی_100Hz.mat`), while the supplied file is `BCICIV_calib_ds1b_100Hz.mat`; this fails on ordinary file systems. Other scripts load the correct name.
- `cnt` is cast to `double` but not scaled from the official 0.1 µV/count representation; plots omit amplitude units.
- Marker labels have one value per trial (200), while the continuous signal has 190,594 rows. Code such as `signal(labels == 1,:)` treats trial labels as if they were sample-wise labels and cannot correctly epoch the continuous recording.
- Some routines do segment marker-aligned trials, but use one fixed duration and inconsistent channel sets/normalization. A fully specified cue-to-analysis window and consistent preprocessing are needed for meaningful comparison.
- Several variants z-score the entire continuous recording before CV. This allows held-out samples to affect the scaler; fit scaling inside each training fold.
- The source feature scatter scripts have inconsistent axes/semantics. Variance and kurtosis plots sometimes compare two channels within each class while labeling axes as separate classes. The replacement plots explicitly show two frequency features on the axes and numeric classes by color.
- The supplied `csp.m` has ambiguous input/output naming and uses covariance matrices from matrices that callers do not consistently format as channels × time. `CSPSVM.m` passes feature tables where it needs class-separated EEG epochs, and in places calls CSP with the same feature matrix as both classes. CSP must be trained on two classes' training-fold EEG trial covariances.
- `FBCSP.m` indexes continuous rows with trial-level labels, attempts a reshape that does not encode trial/channel/time axes, and applies a feature matrix projection in a different shape. The replacement fits a filter-bank CSP separately within each training fold and concatenates log-variance features per epoch.
- Some scripts duplicate the cross-validation loop or accumulate duplicate out-of-fold predictions. Make one prediction per held-out trial.
- The supplied ROC code calls `perfcurve` on hard class predictions. ROC/AUC must use a continuous score (SVM margin or class probability), not only the thresholded label.
- The attached `SVM.png` states 56%, but no data split, fold assignment, feature configuration or version is tied to that single value. The module therefore treats it as an unverified source result.
- The prompt requests ICA artifact removal, but the supplied scripts do not document a reproducible component-rejection list or objective artifact evidence. The repository includes an optional extended-Infomax fit workflow and explicitly requires component inspection; it does not invent removed components or claim an accuracy gain.

## Reproducible result provenance

The corrected Python pipeline re-extracts 200 marker epochs from the local official MAT file, with balanced `−1/+1` counts. It filters each 4-second epoch, computes CAR across the selected central channels, creates per-trial features, then refits standardization/CSP/FBCSP and the classifier inside each training fold. It saves fold means, fold SD, pooled out-of-fold predictions, a confusion matrix and an ROC curve from continuous held-out scores. The result is a within-session teaching evaluation; a stronger scientific estimate requires nested or repeated CV and/or untouched evaluation-session testing.
