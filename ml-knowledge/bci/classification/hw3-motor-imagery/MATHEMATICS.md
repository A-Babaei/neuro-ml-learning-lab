# Mathematical formulation

For trial $i$, let $X_i\in\mathbb{R}^{C\times T}$ contain $C$ channels and $T$ samples, with label $y_i\in\{-1,+1\}$. All transformations estimated from data (scalers, CSP filters, feature selectors and classifiers) are learned from training folds only.

## Preprocessing and epoching

For sampling frequency $f_s$ and zero-based marker index $p_i$, a duration-$L$ epoch is

$$X_i = X[p_i:p_i+\lfloor Lf_s\rfloor,:]^{\mathsf T}.$$

The scripts use $L=4\,\mathrm{s}$ from each cue marker and reject out-of-range markers. A Butterworth bandpass is applied with forward-backward filtering within each epoch, giving zero phase but noncausal processing and possible boundary transients. For each sample, CAR is

$$x_{i,c}^{\mathrm{CAR}}[t]=x_{i,c}[t]-\frac{1}{C}\sum_{j=1}^{C}x_{i,j}[t].$$

## Trial-wise features

For a channel time series $x[t]$ of $T$ samples, sample variance and excess-free Fisher kurtosis are computed as

$$s^2=\frac{1}{T-1}\sum_{t=1}^{T}(x[t]-\bar{x})^2,\qquad
\kappa=\frac{\frac{1}{T}\sum_t(x[t]-\bar{x})^4}{\left(\frac{1}{T}\sum_t(x[t]-\bar{x})^2\right)^2}.$$

The implementation documents SciPy's Fisher convention (normal distribution near zero), and uses band-power estimates from Welch's method:

$$P_{[f_a,f_b]}=\int_{f_a}^{f_b}\hat{S}_{xx}(f)\,df.$$

The illustrative bands are Delta $[0.5,4)$ Hz, Theta $[4,8)$ Hz, Alpha $[8,12]$ Hz, and Beta $[12,30]$ Hz. Band boundaries are conventional approximations, not unique biological definitions. Log-power can reduce scale skew; log transform and standardization must be applied consistently inside CV.

## SVM and KNN

An RBF SVM solves the soft-margin objective

$$\min_{w,b,\xi}\frac{1}{2}\|w\|^2+C\sum_i\xi_i,\quad
y_i(w^{\mathsf T}\phi(x_i)+b)\ge1-\xi_i,\quad \xi_i\ge0,$$

with kernel $K(x_i,x_j)=\exp(-\gamma\|x_i-x_j\|^2)$. The example uses fixed $C$ and $\gamma$ after fold-wise standardization. KNN predicts by majority vote among the $k$ nearest standardized training feature vectors. It is scale-sensitive; standardization parameters are fit on the training fold only. Hyperparameter tuning requires an inner CV loop.

## Common Spatial Patterns (CSP)

For class $k\in\{1,2\}$, estimate a normalized trial covariance

$$\Sigma_k=\frac{1}{N_k}\sum_{i:y_i=k}\frac{X_iX_i^{\mathsf T}}{\operatorname{tr}(X_iX_i^{\mathsf T})}.$$

Find spatial filters $w$ solving the generalized eigenproblem

$$\Sigma_1w=\lambda(\Sigma_1+\Sigma_2)w.$$

Eigenvectors with eigenvalues near 1 maximize projected variance for class 1 relative to class 2; eigenvalues near 0 do the reverse. Select $m$ filters from each end, project $Z_i=W^{\mathsf T}X_i$, then use normalized log-variance features

$$f_{i,j}=\log\frac{\operatorname{var}(Z_{i,j})}{\sum_{q=1}^{2m}\operatorname{var}(Z_{i,q})}.$$

Covariance regularization may be needed when rank is low or channels are numerous. CAR imposes a rank constraint; the implementation uses a small diagonal shrinkage and computes filters on each training fold only.

## Filter Bank CSP (FBCSP)

For frequency bands $B_b$, filter each trial to obtain $X_i^{(b)}$, fit a separate CSP transform $W_b$ on the training fold, and compute

$$f_i^{\mathrm{FBCSP}}=\left[f_i^{(1)},f_i^{(2)},\ldots,f_i^{(B)}\right].$$

The feature bank in this teaching example uses Delta, Theta, Alpha and Beta bands. A production FBCSP pipeline often selects discriminative band/filter features and tunes those choices inside nested CV; this example keeps a fixed small number of components per band to make comparisons transparent.

## Evaluation

For predictions pooled from held-out folds, accuracy is

$$\mathrm{Accuracy}=\frac{TP+TN}{TP+TN+FP+FN}.$$

The ROC curve varies a decision threshold over continuous SVM decision scores (not hard class labels); AUC summarizes the curve. Confusion-matrix axes and positive class must be declared. Fold-wise mean and standard deviation are descriptive for this single partition and are not confidence intervals. Feature selection, CSP, scaling and hyperparameter tuning outside each training fold leak information and bias performance upward.

## ICA and artifact rejection

An instantaneous ICA model writes $X_i=A S_i+E_i$, estimates $W\approx A^{-1}$, and derives components $S_i=WX_i$. Removing a selected set $R$ reconstructs with those sources omitted:

$$\tilde{X}_i=A M_R W X_i,$$

where $M_R$ has zeros at rejected components and ones elsewhere. ICA does not identify artifacts by itself. Component decisions need maps/time courses/spectra and preferably recorded EOG/ECG references. The supplied assignment materials do not state a reproducible rejection set, so this repository avoids inventing one or claiming post-ICA gains.
