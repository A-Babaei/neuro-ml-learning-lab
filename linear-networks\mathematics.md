# Mathematical Formulation

Throughout, use an input vector $x\in\mathbb{R}^{d}$, weight vector $w\in\mathbb{R}^{d}$, bias $b\in\mathbb{R}$, and augmented vectors $\tilde{x}=[x^\mathsf{T},1]^\mathsf{T}$ and $\tilde{w}=[w^\mathsf{T},b]^\mathsf{T}$. Then the affine response is $z=\tilde{w}^\mathsf{T}\tilde{x}=w^\mathsf{T}x+b$.

## 1. Perceptron classifier

For binary labels $y_i\in\{-1,+1\}$,

$$\hat y_i=\operatorname{sign}(w^\mathsf{T}x_i+b).$$

The decision boundary is the hyperplane $w^\mathsf{T}x+b=0$. One common online rule is

$$\tilde{w}_{t+1}=\tilde{w}_t+\eta y_i\tilde{x}_i\quad\text{if }y_i(\tilde{w}_t^\mathsf{T}\tilde{x}_i)\le 0,$$

and leave weights unchanged for correctly classified points. Here $\eta>0$. Other conventions update on the margin condition $y_i z_i\le\gamma$ or use different tie handling; the exact rule must be stated. For strictly linearly separable finite data, the classical perceptron convergence result guarantees finite mistake updates under standard assumptions. It does not guarantee convergence on nonseparable data.

## 2. Adaline and LMS

Adaline uses the continuous linear output $\hat y=w^\mathsf{T}x+b$ and minimizes squared error. For sample $i$,

$$e_i=y_i-\hat y_i,\qquad E_i=\frac12e_i^2.$$

The stochastic gradient/LMS update is

$$\tilde{w}_{t+1}=\tilde{w}_{t}+\eta e_i\tilde{x}_i.$$

The factor $1/2$ in $E_i$ cancels the 2 in the derivative. Batch gradient descent for $N$ examples uses $\tilde X$ with rows $\tilde x_i^\mathsf{T}$:

$$J(\tilde w)=\frac{1}{2N}\|\tilde X\tilde w-y\|_2^2,\qquad
\nabla J=\frac{1}{N}\tilde X^\mathsf{T}(\tilde X\tilde w-y).$$

LMS is a stochastic approximation to the Wiener/least-squares solution. Step-size limits depend on input statistics and scaling; too-large $\eta$ can diverge. For binary prediction, threshold the learned score only after fitting. Squared-error training is not the perceptron criterion.

## 3. Least squares

The batch least-squares estimator solves

$$\hat w_{LS}=\arg\min_w\|Xw-y\|_2^2.$$

If $X$ has full column rank, $\hat w=(X^\mathsf{T}X)^{-1}X^\mathsf{T}y$; computing this inverse explicitly is numerically discouraged. Use QR/SVD solvers such as `lstsq`. If rank deficient, the minimum-norm solution is $X^+y$ (Moore–Penrose pseudoinverse).

## 4. Ridge regression and Gaussian MAP

Ridge regression minimizes

$$\hat w_\lambda=\arg\min_w\left[\frac12\|Xw-y\|_2^2+\frac{\lambda}{2}\|w\|_2^2\right],$$

giving $(X^\mathsf{T}X+\lambda I)\hat w=X^\mathsf{T}y$ for $\lambda>0$. Usually the intercept is not penalized; implementations should make that choice explicit.

Under the model $y=Xw+\epsilon$, with $\epsilon\sim\mathcal{N}(0,\sigma^2 I)$ and independent Gaussian prior $w\sim\mathcal{N}(0,\tau^2I)$, the posterior mode minimizes

$$\frac{1}{2\sigma^2}\|Xw-y\|_2^2+\frac{1}{2\tau^2}\|w\|_2^2,$$

which is ridge with $\lambda=\sigma^2/\tau^2$ under this objective scaling. Different conventions rescale $\lambda$; feature scaling and whether the bias is penalized also matter.

## 5. Geometry and scaling

All three decision rules use an affine score. Feature scaling changes distances, gradient magnitudes, and the effective regularization. Fit the scaler on training data only, apply those fitted values to validation/test data, and tune $\lambda$/step size without the test set.
