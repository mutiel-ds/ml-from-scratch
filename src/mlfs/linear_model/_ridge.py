"""Ridge regression (L2-regularized least squares)."""

from typing import Literal, Self

import numpy as np

from mlfs._typing import ArrayLike, FloatArray
from mlfs.base import BaseRegressor, check_is_fitted
from mlfs.utils._optimize import (
    check_gradient_descent_params,
    check_lbfgs_params,
    gradient_descent,
    lbfgs,
)
from mlfs.utils.validation import check_array, check_n_features, check_X_y

__all__ = ["Ridge"]

_SOLVERS = ("solve", "lstsq", "gradient_descent", "lbfgs")


def _gradient_from_residuals(
    w: FloatArray, residuals: FloatArray, X: FloatArray, *, alpha: float
) -> FloatArray:
    r"""Compute :func:`_gradient` from the residuals :math:`r = Xw - y`."""
    gradient: FloatArray = (X.T @ residuals + alpha * w) / X.shape[0]
    return gradient


def _gradient(
    w: FloatArray, X: FloatArray, y: FloatArray, *, alpha: float
) -> FloatArray:
    r"""Gradient of the loss of :func:`_loss_and_gradient` with respect to w.

    .. math::

        \nabla_w L = \frac{1}{n} \left( X^\top (Xw - y) + \alpha w \right)
    """
    return _gradient_from_residuals(w, X @ w - y, X, alpha=alpha)


def _loss_and_gradient(
    w: FloatArray, X: FloatArray, y: FloatArray, *, alpha: float
) -> tuple[float, FloatArray]:
    r"""Penalized half mean squared error and its gradient.

    .. math::

        L = \frac{1}{2n} \left( \lVert Xw - y \rVert_2^2
        + \alpha \lVert w \rVert_2^2 \right)

    The residuals are computed once and shared by the two results.
    """
    residuals = X @ w - y
    loss = float(residuals @ residuals + alpha * (w @ w)) / (2 * X.shape[0])
    return loss, _gradient_from_residuals(w, residuals, X, alpha=alpha)


class Ridge(BaseRegressor):
    r"""Linear least squares with L2 regularization (ridge regression).

    Fits a linear model :math:`\hat{y} = Xw + b` by minimizing

    .. math::

        \min_{w, b} \; \lVert y - Xw - b \rVert_2^2
        + \alpha \lVert w \rVert_2^2 .

    The penalty shrinks the weights towards zero. The intercept :math:`b` is
    deliberately not penalized: otherwise adding a constant to ``y`` would
    change the slopes. Setting the gradient with respect to :math:`b` to zero
    gives :math:`b = \bar{y} - \bar{x}^\top w`, which is the same as fitting
    the weights on centered data :math:`X_c = X - \bar{x}` and
    :math:`y_c = y - \bar{y}`.

    Setting the gradient with respect to :math:`w` to zero gives the
    regularized normal equation

    .. math::

        (X_c^\top X_c + \alpha I)\, w = X_c^\top y_c .

    For :math:`\alpha > 0` the matrix is symmetric positive definite (its
    eigenvalues are :math:`\lambda_i + \alpha`), so the system always has a
    unique solution, even with collinear features. For :math:`\alpha = 0`
    the problem reduces to ordinary least squares. In the basis of the
    singular value decomposition of :math:`X_c`, each component of the
    solution is multiplied by :math:`\sigma_i^2 / (\sigma_i^2 + \alpha)`, so
    directions with small singular values are shrunk the most.

    Four solvers are available. None of them inverts a matrix explicitly.

    * ``"solve"`` solves the regularized normal equation with
      ``numpy.linalg.solve``. It is fast, but forming :math:`X_c^\top X_c`
      squares the condition number, and it fails for :math:`\alpha = 0` with
      collinear features.
    * ``"lstsq"`` solves the equivalent augmented least squares problem

      .. math::

          \min_w \left\lVert
          \begin{pmatrix} X_c \\ \sqrt{\alpha} I \end{pmatrix} w
          - \begin{pmatrix} y_c \\ 0 \end{pmatrix}
          \right\rVert_2^2

      with ``numpy.linalg.lstsq`` (SVD based). It is more stable and also
      handles :math:`\alpha = 0`.
    * ``"gradient_descent"`` minimizes
      :math:`\frac{1}{2n}(\lVert X_c w - y_c \rVert_2^2 + \alpha \lVert w
      \rVert_2^2)`, whose gradient is
      :math:`\frac{1}{n}(X_c^\top (X_c w - y_c) + \alpha w)`, with fixed-size
      steps against the gradient, starting from :math:`w = 0`. The factor
      :math:`1/(2n)` does not move the minimizer, so all solvers agree.
    * ``"lbfgs"`` minimizes the same loss from the same start with a
      quasi-Newton method: it estimates the curvature from the last few
      gradients and picks each step length with a line search, so it needs no
      learning rate and typically far fewer iterations. See Liu and Nocedal,
      "On the limited memory BFGS method for large scale optimization",
      *Mathematical Programming* 45 (1989),
      https://doi.org/10.1007/BF01589116.

    The closed-form solvers are exact and have nothing to tune, so one of them
    is the default. The iterative solvers are mainly useful for learning and
    comparison.

    Parameters
    ----------
    alpha : float, default=1.0
        Regularization strength, finite and ``>= 0``. Larger values shrink the
        weights more; ``0`` is ordinary least squares.
    fit_intercept : bool, default=True
        Whether to fit an intercept. If False, the model passes through the
        origin and the data is not centered.
    solver : {"solve", "lstsq", "gradient_descent", "lbfgs"}, default="solve"
        How the weights are computed; see above.
    learning_rate : float, default=0.01
        Step size of gradient descent. Ignored by the other solvers.
    max_iter : int, default=1000
        Maximum number of iterations of ``"gradient_descent"`` and
        ``"lbfgs"``. Ignored by the closed-form solvers.
    tol : float, default=1e-6
        The iterative solvers stop when the norm of the gradient falls below
        this value. Ignored by the closed-form solvers. ``"lbfgs"`` compares
        loss values, so on noisy data a ``tol`` much below ``1e-8`` may be out
        of reach.

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
        Estimated weights.
    intercept_ : float
        Estimated intercept; 0.0 if ``fit_intercept=False``.
    n_features_in_ : int
        Number of features seen during ``fit``.
    n_iter_ : int
        Number of iterations run. Only set by ``solver="gradient_descent"``
        and ``solver="lbfgs"``.

    Examples
    --------
    >>> from mlfs.linear_model import Ridge
    >>> model = Ridge(alpha=2.0).fit([[1], [2], [3]], [2, 4, 6])
    >>> model.coef_
    array([1.])
    >>> model.intercept_
    2.0
    >>> model.predict([[4]])
    array([6.])
    """

    coef_: FloatArray
    intercept_: float
    n_features_in_: int
    n_iter_: int

    def __init__(
        self,
        alpha: float = 1.0,
        fit_intercept: bool = True,
        solver: Literal["solve", "lstsq", "gradient_descent", "lbfgs"] = "solve",
        learning_rate: float = 0.01,
        max_iter: int = 1000,
        tol: float = 1e-6,
    ) -> None:
        self.alpha = alpha
        self.fit_intercept = fit_intercept
        self.solver = solver
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol

    def _check_params(self) -> None:
        """Raise ``ValueError`` if a hyperparameter has an invalid value."""
        # Checking isfinite first also rejects NaN, which would slip through a
        # plain ``alpha < 0`` comparison.
        if not np.isfinite(self.alpha) or self.alpha < 0:
            raise ValueError(f"alpha must be finite and >= 0, got {self.alpha}.")
        if self.solver not in _SOLVERS:
            raise ValueError(f"solver must be one of {_SOLVERS}, got {self.solver!r}.")
        if self.solver == "lbfgs":
            check_lbfgs_params(self.max_iter, self.tol)
        else:
            check_gradient_descent_params(self.learning_rate, self.max_iter, self.tol)

    def _solve(self, X: FloatArray, y: FloatArray) -> FloatArray:
        """Solve the regularized normal equation with ``np.linalg.solve``."""
        n_features = X.shape[1]
        gram = X.T @ X + self.alpha * np.eye(n_features)
        try:
            coef: FloatArray = np.linalg.solve(gram, X.T @ y)
        except np.linalg.LinAlgError as exc:
            # Only reachable for alpha=0 (or tiny alpha) with collinear features.
            raise ValueError(
                "The regularized normal equation is singular. Use alpha > 0 or "
                "solver='lstsq'."
            ) from exc
        return coef

    def _lstsq(self, X: FloatArray, y: FloatArray) -> FloatArray:
        r"""Solve the augmented least squares problem with SVD.

        Stacking :math:`\sqrt{\alpha} I` under ``X`` and zeros under ``y``
        turns the penalty into extra residuals, so the ridge solution is the
        ordinary least squares solution of the stacked system. It avoids
        forming :math:`X^\top X` and also works for ``alpha=0``.
        """
        n_features = X.shape[1]
        X_aug = np.vstack([X, np.sqrt(self.alpha) * np.eye(n_features)])
        y_aug = np.concatenate([y, np.zeros(n_features)])
        coef: FloatArray = np.linalg.lstsq(X_aug, y_aug, rcond=None)[0]
        return coef

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Fit the ridge model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : array-like of shape (n_samples,)
            Target values.

        Returns
        -------
        self : Ridge
            The fitted estimator.

        Raises
        ------
        ValueError
            If a hyperparameter or the data is invalid, if the normal equation
            is singular (``solver="solve"`` with ``alpha=0`` and collinear
            features), if gradient descent diverges, or if the values are too
            large for ``"lbfgs"`` to evaluate the loss.

        Warns
        -----
        ConvergenceWarning
            If ``max_iter`` iterations were not enough to reach ``tol``, or if
            the L-BFGS line search can no longer lower the loss.
        """
        self._check_params()
        X_checked, y_checked = check_X_y(X, y)

        # Centering gives the (unpenalized) intercept for free and never
        # touches the caller's arrays: the subtractions create new ones.
        if self.fit_intercept:
            X_offset = X_checked.mean(axis=0)
            y_offset = float(y_checked.mean())
        else:
            X_offset = np.zeros(X_checked.shape[1])
            y_offset = 0.0
        X_centered = X_checked - X_offset
        y_centered = y_checked - y_offset

        # The iterative solvers are called directly from fit so that their
        # ConvergenceWarning points at the user's fit(...) line.
        if self.solver == "lbfgs":
            coef, self.n_iter_ = lbfgs(
                lambda w: _loss_and_gradient(
                    w, X_centered, y_centered, alpha=self.alpha
                ),
                np.zeros(X_centered.shape[1]),
                max_iter=self.max_iter,
                tol=self.tol,
            )
        elif self.solver == "gradient_descent":
            coef, self.n_iter_ = gradient_descent(
                lambda w: _gradient(w, X_centered, y_centered, alpha=self.alpha),
                np.zeros(X_centered.shape[1]),
                learning_rate=self.learning_rate,
                max_iter=self.max_iter,
                tol=self.tol,
            )
        else:
            if self.solver == "solve":
                coef = self._solve(X_centered, y_centered)
            else:
                coef = self._lstsq(X_centered, y_centered)
            # A previous iterative fit must not leave a stale count.
            vars(self).pop("n_iter_", None)

        self.coef_ = coef
        self.intercept_ = float(y_offset - X_offset @ coef)
        self.n_features_in_ = X_checked.shape[1]
        return self

    def predict(self, X: ArrayLike) -> FloatArray:
        """Predict targets for ``X``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to predict.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            Predicted values :math:`Xw + b`.

        Raises
        ------
        NotFittedError
            If the model has not been fitted.
        ValueError
            If ``X`` is invalid or has a different number of features than
            the data seen during ``fit``.
        """
        check_is_fitted(self)
        X_checked = check_array(X)
        check_n_features(X_checked, self.n_features_in_)
        return X_checked @ self.coef_ + self.intercept_
