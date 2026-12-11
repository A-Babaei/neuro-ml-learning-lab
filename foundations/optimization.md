# Optimization

## Batch, stochastic, and minibatch gradient descent

For a dataset loss $J(\theta)=N^{-1}\sum_i\ell_i(\theta)$, batch gradient descent uses all examples per update; stochastic gradient descent uses one; minibatch SGD uses a subset $B_t$:

$$\theta_{t+1}=\theta_t-\eta_t\frac{1}{|B_t|}\sum_{i\in B_t}\nabla_\theta\ell_i(\theta_t).$$

Minibatches trade gradient-noise against memory and throughput. Shuffle training examples each epoch when the data structure permits it; preserve meaningful temporal order for stateful sequence training.

## Momentum and Adam

Momentum accumulates a smoothed direction:

$$v_t=\beta v_{t-1}+g_t,\qquad \theta_{t+1}=\theta_t-\eta v_t.$$

Adam tracks first and second gradient moments and applies bias correction. It is often a useful baseline, not a universal best optimizer. Always record optimizer, learning rate, batch size, schedule, stopping rule, and random seed.

## Learning-rate schedules and stopping

Fixed, step-decay, cosine, and warmup schedules are common. Choose schedule and stopping criteria using validation data only. Early stopping selects a checkpoint based on validation performance and therefore is a model-selection procedure.

## Gradient checking

For a scalar parameter $\theta_j$, compare the analytic gradient with a central finite difference:

$$g_j^{\mathrm{numeric}}=\frac{J(\theta+\epsilon e_j)-J(\theta-\epsilon e_j)}{2\epsilon}.$$

Use small deterministic examples, double precision, and a relative error measure. Gradient checking is a debugging method, not model validation.
