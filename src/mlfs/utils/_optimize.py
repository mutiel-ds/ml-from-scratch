"""Optimizers shared by the iterative estimators.

Private module: estimators import it as ``mlfs.utils._optimize``. Each
estimator supplies only the gradient of its own loss; the stopping rule, the
divergence check and the convergence warning live here, so every iterative
solver in the package behaves the same way.
"""

import warnings
from collections import deque
from collections.abc import Callable

import numpy as np

from mlfs._typing import FloatArray, NDArray
from mlfs.exceptions import ConvergenceWarning

__all__ = [
    "check_gradient_descent_params",
    "check_lbfgs_params",
    "check_sgd_params",
    "gradient_descent",
    "lbfgs",
    "sgd",
]


def check_gradient_descent_params(
    learning_rate: float, max_iter: int, tol: float
) -> None:
    """Validate the hyperparameters of :func:`gradient_descent`.

    Parameters
    ----------
    learning_rate : float
        Step size; must be finite and ``> 0``.
    max_iter : int
        Maximum number of updates; must be ``>= 1``.
    tol : float
        Gradient-norm threshold; must be finite and ``>= 0``.

    Raises
    ------
    ValueError
        If any of the values is out of range.
    """
    # Checking isfinite first also rejects NaN, which would slip through a
    # plain range check because every comparison with NaN is False.
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError(f"learning_rate must be finite and > 0, got {learning_rate}.")
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter}.")
    if not np.isfinite(tol) or tol < 0:
        raise ValueError(f"tol must be finite and >= 0, got {tol}.")


def gradient_descent(
    gradient: Callable[[FloatArray], FloatArray],
    initial: FloatArray,
    *,
    learning_rate: float,
    max_iter: int,
    tol: float,
) -> tuple[FloatArray, int]:
    r"""Minimize a differentiable function by batch gradient descent.

    Starting from ``initial``, repeat the update

    .. math::

        \theta \leftarrow \theta - \eta \, \nabla L(\theta)

    until :math:`\lVert \nabla L(\theta) \rVert_2 <` ``tol`` or ``max_iter``
    updates have been made. The gradient is evaluated ``max_iter + 1`` times,
    so the parameters reached by the last update are also checked against
    ``tol``.

    Call it directly from the estimator's ``fit``: the warning uses
    ``stacklevel=3`` so that it points at the user's ``fit(...)`` line.

    Parameters
    ----------
    gradient : callable
        Maps parameters of shape ``(n_params,)`` to the gradient of the loss
        at those parameters, with the same shape.
    initial : ndarray of shape (n_params,)
        Starting parameters. Not modified.
    learning_rate : float
        Step size :math:`\eta`.
    max_iter : int
        Maximum number of updates.
    tol : float
        Stop when the Euclidean norm of the gradient falls below this value.

    Returns
    -------
    params : ndarray of shape (n_params,)
        The final parameters.
    n_iter : int
        The number of updates performed.

    Raises
    ------
    ValueError
        If the parameters stop being finite (the learning rate is too large).

    Warns
    -----
    ConvergenceWarning
        If ``max_iter`` updates were not enough to reach ``tol``.

    Examples
    --------
    Minimize :math:`L(\theta) = \frac{1}{2}(\theta - 3)^2`, whose gradient is
    :math:`\theta - 3`. With a step size of 1, one update reaches the minimum:

    >>> import numpy as np
    >>> from mlfs.utils._optimize import gradient_descent
    >>> gradient_descent(
    ...     lambda theta: theta - 3,
    ...     np.zeros(1),
    ...     learning_rate=1.0,
    ...     max_iter=10,
    ...     tol=1e-6,
    ... )
    (array([3.]), 1)
    """
    params = initial.copy()

    # A learning rate that is too large makes the parameters overflow to inf
    # and then NaN. That is reported below as an error, so NumPy's own
    # overflow warnings would only be noise.
    with np.errstate(over="ignore", invalid="ignore"):
        n_iter = 0
        while True:
            grad = gradient(params)
            if np.linalg.norm(grad) < tol:
                return params, n_iter
            if n_iter == max_iter:
                break  # out of updates; the last parameters were just checked
            params = params - learning_rate * grad
            n_iter += 1
            if not np.all(np.isfinite(params)):
                raise ValueError(
                    "Gradient descent diverged: the weights are not finite. "
                    "Use a smaller learning_rate or scale the features."
                )

    warnings.warn(
        f"Gradient descent did not converge within max_iter={max_iter} "
        "iterations. Increase max_iter or learning_rate, or scale the "
        "features.",
        ConvergenceWarning,
        stacklevel=3,
    )
    return params, max_iter


# Strong Wolfe constants, the usual choice for quasi-Newton methods (Nocedal
# and Wright, "Numerical Optimization", 2nd ed., section 3.1).
_C1 = 1e-4  # sufficient decrease
_C2 = 0.9  # curvature
_MAX_LINE_SEARCH = 40  # evaluations allowed per phase of the line search
_EPS = float(np.finfo(np.float64).eps)
# Past steps kept to approximate the inverse Hessian; 10 is SciPy's and
# scikit-learn's default and enough for the smooth convex losses here.
_MEMORY = 10


def check_lbfgs_params(max_iter: int, tol: float) -> None:
    """Validate the hyperparameters of :func:`lbfgs`.

    Parameters
    ----------
    max_iter : int
        Maximum number of iterations; must be ``>= 1``.
    tol : float
        Gradient-norm threshold; must be finite and ``>= 0``.

    Raises
    ------
    ValueError
        If any of the values is out of range.
    """
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter}.")
    if not np.isfinite(tol) or tol < 0:
        raise ValueError(f"tol must be finite and >= 0, got {tol}.")


LossAndGradient = Callable[[FloatArray], tuple[float, FloatArray]]
_Point = tuple[float, float, FloatArray]  # step, loss, gradient


def lbfgs(
    loss_and_gradient: LossAndGradient,
    initial: FloatArray,
    *,
    max_iter: int,
    tol: float,
) -> tuple[FloatArray, int]:
    r"""Minimize a smooth function with L-BFGS.

    L-BFGS is a quasi-Newton method: it moves along
    :math:`d_k = -H_k \nabla L(\theta_k)`, where :math:`H_k` approximates the
    inverse Hessian from the last 10 steps
    :math:`s_i = \theta_{i+1} - \theta_i` and gradient changes
    :math:`y_i = \nabla L(\theta_{i+1}) - \nabla L(\theta_i)`, without ever
    storing a matrix. Each update satisfies the secant condition
    :math:`H_{k+1} y_k = s_k`, and :math:`H_k d` is computed by the two-loop
    recursion in :math:`O(n)` time.

    The step length along :math:`d_k` is chosen by a line search that
    satisfies the strong Wolfe conditions

    .. math::

        L(\theta_k + \alpha d_k)
        \le L(\theta_k) + c_1 \alpha \nabla L(\theta_k)^\top d_k,
        \qquad
        \lvert \nabla L(\theta_k + \alpha d_k)^\top d_k \rvert
        \le c_2 \lvert \nabla L(\theta_k)^\top d_k \rvert,

    with :math:`c_1 = 10^{-4}` and :math:`c_2 = 0.9`. They guarantee
    :math:`s_k^\top y_k > 0`, which keeps :math:`H_k` positive definite, so
    every :math:`d_k` is a descent direction. There is no learning rate to
    tune. See Nocedal and Wright, *Numerical Optimization* (2nd ed.),
    algorithms 3.5, 3.6 and 7.4.

    It stops when :math:`\lVert \nabla L(\theta) \rVert_2 <` ``tol``, as
    :func:`gradient_descent` does, when the gradient is exactly zero (so
    ``tol=0`` is allowed), or after ``max_iter`` iterations. Call it
    directly from the estimator's ``fit``: its warnings use ``stacklevel=3``
    so that they point at the user's ``fit(...)`` line.

    Parameters
    ----------
    loss_and_gradient : callable
        Maps parameters of shape ``(n_params,)`` to the loss (a float) and its
        gradient (same shape as the parameters). Computing both in one call
        lets the estimator share the work between them.
    initial : ndarray of shape (n_params,)
        Starting parameters. Not modified.
    max_iter : int
        Maximum number of iterations (accepted steps).
    tol : float
        Stop when the Euclidean norm of the gradient falls below this value.

    Returns
    -------
    params : ndarray of shape (n_params,)
        The parameters after the last accepted step.
    n_iter : int
        The number of iterations (accepted steps) performed.

    Raises
    ------
    ValueError
        If the loss or its gradient is not finite at ``initial``.

    Warns
    -----
    ConvergenceWarning
        If ``max_iter`` iterations were not enough to reach ``tol``, or if the
        line search finds no step that lowers the loss enough (usually
        because the loss is flat to machine precision before the gradient
        reaches ``tol``).

    Examples
    --------
    Minimize :math:`L(\theta) = (\theta_0 - 1)^2 + 10 (\theta_1 + 2)^2`.
    Gradient descent needs a small step for the steep direction and then
    crawls along the flat one; L-BFGS learns the curvature:

    >>> import numpy as np
    >>> from mlfs.utils._optimize import lbfgs
    >>> def loss_and_gradient(theta):
    ...     diff = theta - np.array([1.0, -2.0])
    ...     weights = np.array([1.0, 10.0])
    ...     return float(weights @ diff**2), 2 * weights * diff
    >>> params, n_iter = lbfgs(loss_and_gradient, np.zeros(2), max_iter=100, tol=1e-8)
    >>> np.round(params, 6)
    array([ 1., -2.])
    """
    params = initial.copy()
    loss, grad = loss_and_gradient(params)
    if not (np.isfinite(loss) and np.all(np.isfinite(grad))):
        raise ValueError(
            "The loss or its gradient is not finite at the initial parameters."
        )
    steps: deque[FloatArray] = deque(maxlen=_MEMORY)
    changes: deque[FloatArray] = deque(maxlen=_MEMORY)

    # Trial steps can overflow before the line search rejects them; those
    # values are handled below, so NumPy's warnings would only be noise.
    with np.errstate(over="ignore", invalid="ignore"):
        n_iter = 0
        while True:
            grad_norm = float(np.linalg.norm(grad))
            if grad_norm < tol or grad_norm == 0.0:
                return params, n_iter
            if n_iter == max_iter:
                break
            direction = -_two_loop(grad, steps, changes)
            # Without curvature information, the first step is scaled so that
            # it moves the parameters by at most 1.
            first = 1.0 if steps else min(1.0, 1.0 / grad_norm)
            point = _line_search(
                loss_and_gradient, params, loss, grad, direction, first
            )
            if point is None:
                warnings.warn(
                    "L-BFGS stopped early: the line search found no step that "
                    f"lowers the loss enough (gradient norm {grad_norm:.3g}). "
                    "The loss is usually flat to machine precision here; use a "
                    "larger tol or scale the features.",
                    ConvergenceWarning,
                    stacklevel=3,
                )
                return params, n_iter
            step_length, new_loss, new_grad = point
            step = step_length * direction
            change = new_grad - grad
            # The strong Wolfe conditions make this positive in exact
            # arithmetic; skipping a pair that rounding broke keeps H positive
            # definite.
            if step @ change > _EPS * (change @ change):
                steps.append(step)
                changes.append(change)
            params = params + step
            loss, grad = new_loss, new_grad
            n_iter += 1

    warnings.warn(
        f"L-BFGS did not converge within max_iter={max_iter} iterations. "
        "Increase max_iter or scale the features.",
        ConvergenceWarning,
        stacklevel=3,
    )
    return params, max_iter


def _two_loop(
    grad: FloatArray, steps: deque[FloatArray], changes: deque[FloatArray]
) -> FloatArray:
    r"""Return :math:`H \nabla L` by the L-BFGS two-loop recursion."""
    q = grad.copy()
    rhos = [1.0 / float(y @ s) for s, y in zip(steps, changes, strict=True)]
    alphas: list[float] = []
    for s, y, rho in zip(
        reversed(steps), reversed(changes), reversed(rhos), strict=True
    ):
        alpha = rho * float(s @ q)
        q = q - alpha * y
        alphas.append(alpha)
    if steps:
        # Scale the initial inverse Hessian to the latest curvature, so that a
        # step of length 1 is usually accepted.
        q = q * float(steps[-1] @ changes[-1]) / float(changes[-1] @ changes[-1])
    for s, y, rho, alpha in zip(steps, changes, rhos, reversed(alphas), strict=True):
        beta = rho * float(y @ q)
        q = q + (alpha - beta) * s
    return q


def _line_search(
    loss_and_gradient: LossAndGradient,
    params: FloatArray,
    loss: float,
    grad: FloatArray,
    direction: FloatArray,
    first: float,
) -> _Point | None:
    """Find a step length that satisfies the strong Wolfe conditions.

    Algorithm 3.5 of Nocedal and Wright: grow the step until it overshoots,
    then narrow the bracket with :func:`_zoom`. Returns None if no such step
    is found, which happens when the loss is flat to machine precision.
    """
    slope = float(grad @ direction)

    def evaluate(step: float) -> tuple[float, FloatArray, float]:
        new_loss, new_grad = loss_and_gradient(params + step * direction)
        return float(new_loss), new_grad, float(new_grad @ direction)

    previous: tuple[float, float, float] = (0.0, loss, slope)  # step, loss, slope
    step = first
    for i in range(_MAX_LINE_SEARCH):
        new_loss, new_grad, new_slope = evaluate(step)
        if (
            not np.isfinite(new_loss)
            or new_loss > loss + _C1 * step * slope
            or (i > 0 and new_loss >= previous[1])
        ):
            return _zoom(evaluate, loss, slope, previous, (step, new_loss, new_slope))
        if abs(new_slope) <= -_C2 * slope:
            return step, new_loss, new_grad
        if new_slope >= 0:
            return _zoom(evaluate, loss, slope, (step, new_loss, new_slope), previous)
        previous = (step, new_loss, new_slope)
        step *= 2.0
    return None


def _zoom(
    evaluate: Callable[[float], tuple[float, FloatArray, float]],
    loss: float,
    slope: float,
    low: tuple[float, float, float],
    high: tuple[float, float, float],
) -> _Point | None:
    """Narrow a bracket that contains a strong Wolfe step (Algorithm 3.6).

    ``low`` is the end with the lower loss that satisfies sufficient
    decrease; ``high`` is the other end. Each is (step, loss, slope).
    """
    for _ in range(_MAX_LINE_SEARCH):
        step = _interpolate(low, high)
        new_loss, new_grad, new_slope = evaluate(step)
        if (
            not np.isfinite(new_loss)
            or new_loss > loss + _C1 * step * slope
            or new_loss >= low[1]
        ):
            high = (step, new_loss, new_slope)
        else:
            if abs(new_slope) <= -_C2 * slope:
                return step, new_loss, new_grad
            if new_slope * (high[0] - low[0]) >= 0:
                high = low
            low = (step, new_loss, new_slope)
    return None


def _interpolate(
    low: tuple[float, float, float], high: tuple[float, float, float]
) -> float:
    """Minimize the quadratic through the bracket ends, kept inside it.

    The quadratic matches the loss and slope at ``low`` and the loss at
    ``high``. Its minimizer is clipped to the middle 80% of the bracket, so
    every trial shrinks the bracket by at least 10%; a non-finite loss at
    ``high`` or a quadratic without a minimum falls back to bisection.
    """
    (a_low, f_low, d_low), (a_high, f_high, _) = low, high
    width = a_high - a_low
    curvature = (f_high - f_low - d_low * width) / width**2
    if not (np.isfinite(curvature) and curvature > 0):
        return a_low + 0.5 * width
    offset = -d_low / (2.0 * curvature)
    lower, upper = sorted((0.1 * width, 0.9 * width))
    return a_low + min(max(offset, lower), upper)


def check_sgd_params(
    learning_rate: float,
    batch_size: int,
    max_iter: int,
    tol: float,
    n_iter_no_change: int,
) -> None:
    """Validate the hyperparameters of :func:`sgd`.

    Parameters
    ----------
    learning_rate : float
        Step size; must be finite and ``> 0``.
    batch_size : int
        Samples per update; must be ``>= 1``.
    max_iter : int
        Maximum number of epochs; must be ``>= 1``.
    tol : float
        Minimum improvement of the loss; must be finite and ``>= 0``.
    n_iter_no_change : int
        Epochs without improvement before stopping; must be ``>= 1``.

    Raises
    ------
    ValueError
        If any of the values is out of range.
    """
    check_gradient_descent_params(learning_rate, max_iter, tol)
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
    if n_iter_no_change < 1:
        raise ValueError(f"n_iter_no_change must be >= 1, got {n_iter_no_change}.")


def sgd(
    loss: Callable[[FloatArray], float],
    gradient: Callable[[FloatArray, NDArray[np.intp]], FloatArray],
    initial: FloatArray,
    n_samples: int,
    *,
    learning_rate: float,
    batch_size: int,
    max_iter: int,
    tol: float,
    n_iter_no_change: int,
    rng: np.random.Generator,
) -> tuple[FloatArray, int]:
    r"""Minimize an average loss by mini-batch stochastic gradient descent.

    Each epoch shuffles the samples and splits them into consecutive batches
    :math:`B` of ``batch_size`` samples (the last one may be smaller). Each
    batch makes one update with the gradient of the average loss over the
    batch only:

    .. math::

        \theta \leftarrow \theta - \eta \, \nabla L_B(\theta),
        \qquad
        L_B(\theta) = \frac{1}{\lvert B \rvert} \sum_{i \in B} \ell_i(\theta).

    That gradient is a noisy but unbiased estimate of the full gradient, and
    much cheaper on large data. With a constant step :math:`\eta` the noise
    keeps the parameters moving around the minimum, so the gradient norm is
    not a useful stopping rule. As in scikit-learn, the full loss is computed
    after each epoch, and fitting stops when it has not fallen below the best
    loss so far minus ``tol`` for ``n_iter_no_change`` epochs in a row. With
    ``batch_size >= n_samples`` every epoch is one step of
    :func:`gradient_descent`.

    Call it directly from the estimator's ``fit``: the warning uses
    ``stacklevel=3`` so that it points at the user's ``fit(...)`` line.

    Parameters
    ----------
    loss : callable
        Maps parameters of shape ``(n_params,)`` to the average loss over all
        samples.
    gradient : callable
        Maps parameters and an integer array of sample indices to the
        gradient of the average loss over those samples, with the shape of the
        parameters.
    initial : ndarray of shape (n_params,)
        Starting parameters. Not modified.
    n_samples : int
        Number of training samples; batches index ``range(n_samples)``.
    learning_rate : float
        Step size :math:`\eta`.
    batch_size : int
        Samples per update. Values above ``n_samples`` use all of them.
    max_iter : int
        Maximum number of epochs (passes over the data).
    tol : float
        Smallest decrease of the loss that counts as an improvement.
    n_iter_no_change : int
        Number of epochs in a row without improvement that stops fitting.
    rng : numpy.random.Generator
        Shuffles the samples; build it from the estimator's ``random_state``
        with :func:`~mlfs.utils.validation.check_random_state`.

    Returns
    -------
    params : ndarray of shape (n_params,)
        The final parameters.
    n_iter : int
        The number of epochs run.

    Raises
    ------
    ValueError
        If the parameters or the loss stop being finite (the learning rate is
        too large).

    Warns
    -----
    ConvergenceWarning
        If ``max_iter`` epochs ended before the stopping rule was met, or if
        fitting stopped with a higher loss than at ``initial`` (the learning
        rate is too large).

    Examples
    --------
    Every sample pulls :math:`\theta` towards 3, with loss
    :math:`\ell_i(\theta) = \frac{1}{2}(\theta - 3)^2`. A step of 1 lands on
    the minimum at the first update, and the loss then stays at 0: one
    improving epoch and two without improvement stop fitting.

    >>> import numpy as np
    >>> from mlfs.utils._optimize import sgd
    >>> params, n_iter = sgd(
    ...     lambda theta: float(0.5 * np.sum((theta - 3) ** 2)),
    ...     lambda theta, batch: theta - 3,
    ...     np.zeros(1),
    ...     n_samples=4,
    ...     learning_rate=1.0,
    ...     batch_size=2,
    ...     max_iter=100,
    ...     tol=1e-6,
    ...     n_iter_no_change=2,
    ...     rng=np.random.default_rng(0),
    ... )
    >>> params, n_iter
    (array([3.]), 3)
    """
    params = initial.copy()
    start_loss = loss(params)
    best_loss = np.inf
    no_improvement = 0

    # A learning rate that is too large makes the parameters overflow; that
    # is reported below as an error, so NumPy's warnings would only be noise.
    with np.errstate(over="ignore", invalid="ignore"):
        for epoch in range(1, max_iter + 1):
            order = rng.permutation(n_samples)
            for start in range(0, n_samples, batch_size):
                params = params - learning_rate * gradient(
                    params, order[start : start + batch_size]
                )
            epoch_loss = loss(params)
            if not (np.all(np.isfinite(params)) and np.isfinite(epoch_loss)):
                raise ValueError(
                    "SGD diverged: the weights or the loss are not finite. "
                    "Use a smaller learning_rate or scale the features."
                )
            if epoch_loss > best_loss - tol:
                no_improvement += 1
            else:
                no_improvement = 0
            best_loss = min(best_loss, epoch_loss)
            if no_improvement >= n_iter_no_change:
                # A loss that keeps rising also stops "improving", so a step
                # that is too large would otherwise end here silently.
                if epoch_loss > start_loss:
                    warnings.warn(
                        "SGD stopped with a higher loss than it started with, "
                        "so it did not converge. Use a smaller learning_rate "
                        "or scale the features.",
                        ConvergenceWarning,
                        stacklevel=3,
                    )
                return params, epoch

    warnings.warn(
        f"SGD did not converge within max_iter={max_iter} epochs. Increase "
        "max_iter, or lower learning_rate or tol, or scale the features.",
        ConvergenceWarning,
        stacklevel=3,
    )
    return params, max_iter
