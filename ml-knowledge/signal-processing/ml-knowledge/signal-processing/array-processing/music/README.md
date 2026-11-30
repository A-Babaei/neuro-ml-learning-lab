# MUSIC: Multiple Signal Classification

MUSIC is a subspace method for estimating narrowband signal frequencies or directions of arrival (DOA) from sensor arrays. This page focuses on a uniform linear array (ULA), includes MATLAB and Python implementations, and records the assumptions and limitations needed to interpret the result correctly.

## Signal model

For $M$ sensors and $K$ narrowband far-field sources, the snapshot model is

$$
\mathbf{x}[n]=\mathbf{A}(\boldsymbol\theta)\mathbf{s}[n]+\mathbf{v}[n],
$$

where $\mathbf{A}=[\mathbf{a}(\theta_1),\ldots,\mathbf{a}(\theta_K)]$ is the steering matrix. For sensor spacing $d$ and wavelength $\lambda$, a ULA steering vector under this page's convention is

$$
\mathbf{a}(\theta)=\left[1,e^{-j2\pi(d/\lambda)\sin\theta},\ldots,e^{-j2\pi(M-1)(d/\lambda)\sin\theta}\right]^T.
$$

At half-wavelength spacing ($d=\lambda/2$), the phase increment is $-j\pi\sin\theta$. **Correction to the supplied scripts:** they set $k=-\pi\sin\theta$ and then multiply by $d=0.5$, yielding $-j(\pi/2)\sin\theta$. This is a factor-of-two error when spacing is already normalized to wavelengths.

Given snapshots in columns of $\mathbf{X}\in\mathbb{C}^{M\times N}$, estimate the covariance:

$$
\widehat{\mathbf{R}}_x=\frac{1}{N}\mathbf{X}\mathbf{X}^H.
$$

For spatially white noise, the $K$ dominant eigenvectors span the signal subspace; the remaining $M-K$ eigenvectors form the noise subspace $\mathbf{E}_n$. True steering vectors are orthogonal to that subspace. MUSIC uses

$$
P_{\mathrm{MUSIC}}(\theta)=\frac{1}{\mathbf{a}(\theta)^H\mathbf{E}_n\mathbf{E}_n^H\mathbf{a}(\theta)}.
$$

The plotted normalized dB spectrum is $10\log_{10}(P(\theta)/\max_\theta P(\theta))$. Peaks estimate directions; they are not calibrated source powers.

## Result figure

The following figure is generated from the included deterministic synthetic demo. Dashed vertical lines mark the known source directions; the peaks in the MUSIC pseudospectrum estimate them.

![MUSIC pseudospectrum with three known source directions](assets/music_spectrum.png)

## Method files

- `matlab/music_spectrum.m`: corrected spectrum estimator.
- `matlab/run_music_demo.m`: reproducible MATLAB demo and plot export.
- `python/music.py`: NumPy implementation.
- `python/run_music_demo.py`: reproducible Python demo and plot export.
- `assets/music_spectrum.png`: generated result figure.
- `assets/music_spectrum_matlab.png`: figure exported when the MATLAB demo is run.
- `references/`: supplied original scripts and Word notes, preserved unchanged.

Run the Python demo from this directory with `python python/run_music_demo.py`. Install its dependencies with `python -m pip install -r python/requirements.txt`. The MATLAB demo uses core MATLAB functions and `exportgraphics` (MATLAB R2020a or later); run `matlab/run_music_demo.m` from MATLAB.

The synthetic example uses a six-element half-wavelength ULA, three uncorrelated sources at $-30^\circ$, $10^\circ$, and $50^\circ$, and complex Gaussian noise. Classical MUSIC assumes $K<M$, a known or consistently estimated source count, distinct steering vectors, and sufficient snapshots. Coherent sources can make covariance rank deficient; spatial smoothing is a common ULA remedy. Spacing above $\lambda/2$ can create grating lobes. MUSIC's super-resolution property depends on its model and does not guarantee resolution for arbitrary close sources.

## References

- R. O. Schmidt, “Multiple Emitter Location and Signal Parameter Estimation,” *IEEE Transactions on Antennas and Propagation*, 34(3), 276–280, 1986.
- H. L. Van Trees, *Optimum Array Processing*, Wiley, 2002.
- MathWorks, `phased.MUSICEstimator`: https://www.mathworks.com/help/phased/ref/phased.musicestimator-system-object.html
