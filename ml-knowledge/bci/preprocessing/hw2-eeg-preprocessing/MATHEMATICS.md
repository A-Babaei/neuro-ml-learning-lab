# Mathematical formulation

Let $X\in\mathbb{R}^{C\times T}$ denote a recording with $C$ channels and $T$ samples; $x_c[t]$ is channel $c$ at time index $t$. In the supplied MAT file, rows are samples and columns are channels, so the code transposes only when a library expects channels-by-time.

## 1. Common average reference (CAR)

At every time sample, estimate the common voltage as

$$
\bar{x}[t]=\frac{1}{C}\sum_{c=1}^{C}x_c[t].
$$

Then reference each channel to this instantaneous mean:

$$
x_c^{\mathrm{CAR}}[t]=x_c[t]-\bar{x}[t],\qquad
X_{\mathrm{CAR}}=\left(I_C-\frac{1}{C}\mathbf{1}\mathbf{1}^{\mathsf T}\right)X.
$$

This transform has rank at most $C-1$ because the CAR-referenced channels sum to zero at each time sample. The reference quality depends on montage coverage, bad/noisy channels, and whether a channel subset is used. CAR is not a universal physiological ground truth.

The supplied MATLAB code instead computes

$$
\mu_{\mathrm{global}}=\frac{1}{C}\sum_{c=1}^{C}\left(\frac{1}{T}\sum_{t=1}^{T}x_c[t]\right)
$$

and subtracts this one scalar from all entries. This removes a global recording offset; it is **not** CAR because it does not calculate the channel mean separately at each sample.

## 2. Named-channel reference

For a verified reference channel $r$,

$$
x_c^{(r)}[t]=x_c[t]-x_r[t].
$$

This operation is valid only when $r$ is an acquired, correctly labeled reference electrode. BCI Competition IV Dataset 1 supplies 59 EEG channel labels and does not include mastoid electrodes. Channel 24 is `CFC8`; therefore subtracting channel 24 is a CFC8 reference, not a mastoid reference.

For linked mastoids, when separate mastoid signals $m_1,m_2$ genuinely exist,

$$
m_{\mathrm{avg}}[t]=\frac{m_1[t]+m_2[t]}{2},\qquad
x_c^{(M)}[t]=x_c[t]-m_{\mathrm{avg}}[t].
$$

## 3. Band-limited resampling and Nyquist condition

For a target sample rate $f_s'$, the Nyquist frequency is $f_N=f_s'/2$. A signal component at or above $f_N$ cannot be represented without aliasing. To preserve an analysis band $[f_1,f_2]$, choose a target rate with $f_s'>2f_2$ and sufficient room for a realizable anti-alias filter transition band.

The discrete-time resampler conceptually filters then changes the sampling grid:

$$
y[m]=\sum_n x[n]h\!\left(\frac{m f_s}{f_s'}-n\right),
$$

where $h$ is the reconstruction / anti-aliasing kernel. The scripts use polyphase FIR resampling (rational up/down factors), and explicitly band-pass the intended band before resampling. For the stated bands, $8$–$12$ Hz at $32$ Hz and $13$–$30$ Hz at $80$ Hz leave Nyquist margins of 4 and 10 Hz. The report’s 24 Hz Alpha and 60 Hz Beta rates put the upper band edge exactly at Nyquist, leaving no practical transition margin.

## 4. Linear blind source separation / ICA model

The instantaneous linear mixture model is

$$
\mathbf{x}[t]=A\mathbf{s}[t]+\mathbf{n}[t],
$$

where $\mathbf{x}[t]\in\mathbb{R}^{C}$ are sensors, $\mathbf{s}[t]\in\mathbb{R}^{K}$ latent components, $A$ is a mixing matrix, and $\mathbf{n}$ is noise/model mismatch. If an estimated unmixing matrix $W$ is available,

$$
\hat{\mathbf{s}}[t]=W\mathbf{x}[t].
$$

For a selected component set $R$, zeroing components and back-projecting gives

$$
\hat{\mathbf{x}}_{\mathrm{keep}}[t]=A\,M_R\,W\mathbf{x}[t],
$$

where $M_R$ is diagonal with zero entries for rejected components and ones for retained components. This only describes the reconstruction; component selection requires evidence and is not encoded by the equation.

ICA is identifiable only up to component scale, sign and permutation under assumptions that vary by algorithm. EEG volume conduction, nonstationarity, correlated sources, rank reduction and noise mean that an estimated component is not automatically a unique anatomical source.

## 5. Extended Infomax

Infomax estimates a demixing transform by maximizing information transfer / non-Gaussianity under a chosen source model. In whitened coordinates $\mathbf{z}=V\mathbf{x}$, the update family has the form

$$
W_{k+1}=W_k+\eta\,\Delta(W_k,\mathbf{z}),
$$

where $\Delta$ is a nonlinear natural-gradient update whose nonlinearity depends on the assumed source distributions. Extended Infomax adapts signs to accommodate both super-Gaussian and sub-Gaussian components; it is not identical to ordinary fixed-nonlinearity Infomax. Software implementations, stopping criteria and preprocessing affect results, so the algorithm and software version must be recorded.

## 6. SOBI (Second-Order Blind Identification)

For centered, whitened observations $\mathbf{z}[t]$, estimate lagged covariance matrices

$$
R_z(\tau_j)=\mathbb{E}\!\left[\mathbf{z}[t]\mathbf{z}[t-\tau_j]^{\mathsf T}\right],\qquad j=1,\ldots,J.
$$

SOBI finds an orthogonal matrix $U$ that jointly approximately diagonalizes these matrices:

$$
\hat{U}=\arg\min_{U^{\mathsf T}U=I}\sum_{j=1}^{J}
\left\|\operatorname{offdiag}\left(U^{\mathsf T}R_z(\tau_j)U\right)\right\|_F^2.
$$

The resulting unmixing matrix is $W=\hat{U}^{\mathsf T}V$ (up to convention). SOBI uses second-order temporal dependence and is suited to sources with distinct autocorrelation structures. It can fail to separate sources with similar temporal covariance, and should not be described as guaranteed more accurate/faster without a defined benchmark.

## 7. EEGLAB `acsobiro`

The source report names `acsobiro`, but does not record its version, parameters or source code. EEGLAB algorithm labels can refer to plugin implementations and variants. Treat it as a specific software implementation, not as a universally standardized third ICA theory. Record the exact EEGLAB and plugin versions, options, lags, convergence and rank. This repository does not assert an exact Python counterpart.

## 8. Evaluation

The provided assignment figures are qualitative visualizations, not an algorithm benchmark. A fair comparison would hold constant data, channel set, rank, preprocessing, artifact labels, stopping criteria, runtime hardware and component selection. Define suitable metrics in advance (e.g. correlation with recorded EOG for ocular components, residual artifact energy, preservation of event-related EEG, or downstream cross-validated task performance). Report uncertainty and avoid selecting components using test labels.
