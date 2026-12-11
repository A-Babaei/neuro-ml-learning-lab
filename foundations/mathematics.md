# Core Mathematics and Notation

Use column vectors unless stated otherwise. For a batch of $N$ examples, implementations may store samples as rows; keep that convention explicit when translating equations into code.

## Affine layer

For layer $\ell$ with width $n_\ell$,

$$z^{(\ell)}=W^{(\ell)}a^{(\ell-1)}+b^{(\ell)},\qquad
a^{(\ell)}=\phi^{(\ell)}(z^{(\ell)}),$$

where $W^{(\ell)}\in\mathbb{R}^{n_\ell\times n_{\ell-1}}$, $b^{(\ell)}\in\mathbb{R}^{n_\ell}$, and $a^{(0)}=x$.

## Objective and regularization

For parameters $\theta$ and training examples $(x_i,y_i)$,

$$J_{\mathrm{data}}(\theta)=\frac{1}{N}\sum_{i=1}^{N}\ell(f_\theta(x_i),y_i),\qquad
J(\theta)=J_{\mathrm{data}}(\theta)+\lambda\Omega(\theta).$$

For L2 weight decay, $\Omega(W)=\tfrac12\sum_\ell\|W^{(\ell)}\|_F^2$; biases are often excluded. The coefficient convention varies by library, so compare definitions before matching hyperparameters.

## Gradient descent

$$\theta_{t+1}=\theta_t-\eta_t\nabla_\theta J(\theta_t).$$

The learning rate $\eta_t$ controls step size. A gradient is local information; nonconvex neural-network objectives do not generally guarantee a unique global minimum.

## Softmax and cross-entropy

For logits $z\in\mathbb{R}^{K}$,

$$p_k=\frac{e^{z_k}}{\sum_j e^{z_j}},\qquad
\ell(p,y)=-\sum_{k=1}^{K}y_k\log p_k,$$

with one-hot target $y$. In implementation, use a numerically stable log-softmax/log-sum-exp and pass logits to APIs that combine softmax with cross-entropy.
