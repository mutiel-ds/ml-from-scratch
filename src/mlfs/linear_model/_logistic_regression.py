"""Logistic regression (L2-regularized), fitted by L-BFGS, GD or SGD."""

from collections.abc import Callable
from typing import Any, Self

import numpy as np

from mlfs._typing import ArrayLike, FloatArray, NDArray, RandomState
from mlfs.base import BaseClassifier, check_is_fitted
from mlfs.utils._optimize import (
    check_gradient_descent_params,
    check_lbfgs_params,
    check_sgd_params,
    gradient_descent,
    lbfgs,
    sgd,
)
from mlfs.utils.validation import (
    check_array,
    check_n_features,
    check_random_state,
    check_X_y,
    encode_labels,
)

__all__ = ["LogisticRegression"]

_SOLVERS = ("lbfgs", "gradient_descent", "sgd")


def _sigmoid(z: FloatArray) -> FloatArray:
    r"""Compute the logistic function :math:`\sigma(z) = 1 / (1 + e^{-z})`.

    Must not overflow or emit warnings for very large ``|z|`` (for example
    ``z = -1000``, where ``np.exp(1000)`` is ``inf``).
    """
    e = np.exp(-np.abs(z))
    return np.where(z < 0, e / (1 + e), 1 / (1 + e))


def _softmax(Z: FloatArray) -> FloatArray:
    r"""Turn each row of scores into class probabilities.

    .. math::

        p_{ik} = \frac{e^{z_{ik}}}{\sum_{j} e^{z_{ij}}}

    Adding a constant to a whole row leaves the result unchanged, so the row
    maximum is subtracted first: the largest exponential is then
    :math:`e^0 = 1`, which can neither overflow nor leave a zero denominator.

    Parameters
    ----------
    Z : ndarray of shape (n_samples, n_classes)
        Linear scores (logits). Not modified.

    Returns
    -------
    P : ndarray of shape (n_samples, n_classes)
        Probabilities; each row sums to 1.
    """
    # keepdims gives shape (n_samples, 1), which broadcasts across the columns.
    exp = np.exp(Z - Z.max(axis=1, keepdims=True))
    P: FloatArray = exp / exp.sum(axis=1, keepdims=True)
    return P


def _gradient(
    params: FloatArray,
    X: FloatArray,
    y: FloatArray,
    *,
    alpha: float,
    fit_intercept: bool,
) -> FloatArray:
    r"""Gradient of the penalized average log-loss with respect to ``params``.

    Parameters
    ----------
    params : ndarray of shape (n_features + 1,) or (n_features,)
        The weights :math:`w`, followed by the intercept :math:`b` when
        ``fit_intercept`` is True.
    X : ndarray of shape (n_samples, n_features)
        Training data.
    y : ndarray of shape (n_samples,)
        Encoded labels, ``0.0`` or ``1.0``.
    alpha : float
        L2 penalty weight (applied to the weights only).
    fit_intercept : bool
        Whether ``params`` ends with an intercept.

    Returns
    -------
    gradient : ndarray with the same shape as ``params``
    """
    w, z = _binary_scores(params, X, fit_intercept=fit_intercept)
    return _gradient_from_scores(w, z, X, y, alpha=alpha, fit_intercept=fit_intercept)


def _binary_scores(
    params: FloatArray, X: FloatArray, *, fit_intercept: bool
) -> tuple[FloatArray, FloatArray]:
    """Split ``params`` into the weights and the scores ``X @ w + b``."""
    if fit_intercept:
        w = params[:-1]
        b = params[-1]
    else:
        w = params
        b = 0.0
    z: FloatArray = X @ w + b
    return w, z


def _gradient_from_scores(
    w: FloatArray,
    z: FloatArray,
    X: FloatArray,
    y: FloatArray,
    *,
    alpha: float,
    fit_intercept: bool,
) -> FloatArray:
    """Compute :func:`_gradient` from the output of :func:`_binary_scores`."""
    # No penalty on the intercept, so it only enters through the residuals.
    n = X.shape[0]
    res = _sigmoid(z) - y

    grad_w: FloatArray = (1 / n) * (X.T @ res + alpha * w)
    if fit_intercept:
        grad_b = (1 / n) * np.sum(res)
        gradient: FloatArray = np.append(grad_w, grad_b)
        return gradient

    return grad_w


def _loss_and_gradient(
    params: FloatArray,
    X: FloatArray,
    y: FloatArray,
    *,
    alpha: float,
    fit_intercept: bool,
) -> tuple[float, FloatArray]:
    r"""Penalized average log-loss and its gradient (see :func:`_gradient`).

    .. math::

        L = \frac{1}{n} \left[ \sum_{i=1}^{n} \log \bigl( 1 + e^{-s_i z_i} \bigr)
        + \frac{\alpha}{2} \lVert w \rVert_2^2 \right],
        \qquad s_i = 2 y_i - 1 .

    Writing each sample's log-loss with the sign :math:`s_i` avoids
    subtracting two large, nearly equal numbers, and ``np.logaddexp``
    evaluates it without overflow.
    """
    w, z = _binary_scores(params, X, fit_intercept=fit_intercept)
    losses = np.logaddexp(0.0, (1 - 2 * y) * z)
    loss = (np.sum(losses) + 0.5 * alpha * (w @ w)) / X.shape[0]
    gradient = _gradient_from_scores(
        w, z, X, y, alpha=alpha, fit_intercept=fit_intercept
    )
    return float(loss), gradient


def _softmax_gradient(
    params: FloatArray,
    X: FloatArray,
    Y: FloatArray,
    *,
    alpha: float,
    fit_intercept: bool,
) -> FloatArray:
    r"""Gradient of the penalized average cross-entropy of softmax regression.

    The parameters form a matrix with one row per class,
    :math:`\Theta = [W \; b]`, flattened row by row because
    the solvers in :mod:`mlfs.utils._optimize` work on vectors. With
    probabilities :math:`P` and one-hot targets :math:`Y`:

    .. math::

        \nabla_W L = \frac{1}{n} \left[ (P - Y)^\top X + \alpha W \right],
        \qquad
        \nabla_{b_k} L = \frac{1}{n} \sum_{i=1}^{n} (p_{ik} - y_{ik}).

    Parameters
    ----------
    params : ndarray of shape (n_classes * (n_features + 1),) or \
            (n_classes * n_features,)
        For each class in turn, its weights followed by its intercept when
        ``fit_intercept`` is True.
    X : ndarray of shape (n_samples, n_features)
        Training data.
    Y : ndarray of shape (n_samples, n_classes)
        One-hot encoded labels.
    alpha : float
        L2 penalty weight (applied to the weights only).
    fit_intercept : bool
        Whether each class's block of ``params`` ends with an intercept.

    Returns
    -------
    gradient : ndarray with the same shape as ``params``
        Laid out like ``params``.
    """
    W, Z = _softmax_scores(params, X, Y.shape[1], fit_intercept=fit_intercept)
    return _softmax_gradient_from_scores(
        W, Z, X, Y, alpha=alpha, fit_intercept=fit_intercept
    )


def _softmax_scores(
    params: FloatArray, X: FloatArray, n_classes: int, *, fit_intercept: bool
) -> tuple[FloatArray, FloatArray]:
    """Return the weight matrix in ``params`` and the logits ``X @ W.T + b``."""
    n_features = X.shape[1]
    theta = params.reshape(n_classes, -1)
    W = theta[:, :n_features]
    b = theta[:, n_features] if fit_intercept else 0.0
    Z: FloatArray = X @ W.T + b
    return W, Z


def _softmax_gradient_from_scores(
    W: FloatArray,
    Z: FloatArray,
    X: FloatArray,
    Y: FloatArray,
    *,
    alpha: float,
    fit_intercept: bool,
) -> FloatArray:
    """Compute :func:`_softmax_gradient` from the output of :func:`_softmax_scores`."""
    n = X.shape[0]
    # No penalty on the intercepts, so they only enter through the residuals.
    residuals = _softmax(Z) - Y

    grad_W: FloatArray = (residuals.T @ X + alpha * W) / n
    if fit_intercept:
        grad_b = residuals.sum(axis=0) / n
        gradient: FloatArray = np.column_stack([grad_W, grad_b]).ravel()
        return gradient

    return grad_W.ravel()


def _softmax_loss_and_gradient(
    params: FloatArray,
    X: FloatArray,
    Y: FloatArray,
    *,
    alpha: float,
    fit_intercept: bool,
) -> tuple[float, FloatArray]:
    r"""Penalized cross-entropy and its gradient (see :func:`_softmax_gradient`).

    With :math:`d_{ik} = z_{ik} - z_{i y_i}`, the score of class :math:`k`
    relative to the true class :math:`y_i`:

    .. math::

        L = \frac{1}{n} \left[ \sum_{i=1}^{n} \log \sum_{k=1}^{K} e^{d_{ik}}
        + \frac{\alpha}{2} \lVert W \rVert_F^2 \right].

    The logarithm of the sum of exponentials is computed by factoring out the
    largest term (log-sum-exp), so it cannot overflow.
    """
    W, Z = _softmax_scores(params, X, Y.shape[1], fit_intercept=fit_intercept)
    D = Z - np.sum(Z * Y, axis=1, keepdims=True)
    largest = D.max(axis=1, keepdims=True)
    losses = largest[:, 0] + np.log(np.sum(np.exp(D - largest), axis=1))
    loss = (np.sum(losses) + 0.5 * alpha * np.sum(W**2)) / X.shape[0]
    gradient = _softmax_gradient_from_scores(
        W, Z, X, Y, alpha=alpha, fit_intercept=fit_intercept
    )
    return float(loss), gradient


def _batch_gradient(
    params: FloatArray,
    batch: NDArray[np.intp],
    X: FloatArray,
    targets: FloatArray,
    *,
    gradient: Callable[..., FloatArray],
    alpha: float,
    fit_intercept: bool,
) -> FloatArray:
    r"""Gradient of the loss with the data term averaged over ``batch`` only.

    The log-loss is averaged over the samples :math:`B` of the batch, while
    the penalty keeps the :math:`1/n` of the whole data set:

    .. math::

        \nabla L_B = \frac{1}{\lvert B \rvert} \sum_{i \in B} \nabla \ell_i
        + \frac{\alpha}{n} w .

    ``gradient`` is :func:`_gradient` or :func:`_softmax_gradient`, and
    ``targets`` the labels or one-hot rows that it expects.
    """
    n = X.shape[0]
    # A batch of every sample is the data in another order. Using the data
    # itself makes that step identical to gradient descent's, instead of
    # equal only up to the rounding of a reordered sum.
    rows: slice | NDArray[np.intp] = slice(None) if batch.size == n else batch
    # ``gradient`` divides alpha by the batch size; scaling it by |B| / n
    # turns that into alpha / n.
    return gradient(
        params,
        X[rows],
        targets[rows],
        alpha=alpha * (batch.size / n),
        fit_intercept=fit_intercept,
    )


class LogisticRegression(BaseClassifier):
    r"""Logistic regression with L2 regularization.

    **Two classes.** The probability of the positive class (the second of the
    sorted class labels) is modelled as

    .. math::

        P(y = 1 \mid x) = \sigma(x^\top w + b),
        \qquad \sigma(z) = \frac{1}{1 + e^{-z}} ,

    and the parameters minimize the average log-loss (binary cross-entropy)
    plus an L2 penalty on the weights:

    .. math::

        L(w, b) = \frac{1}{n} \left[
        -\sum_{i=1}^{n} \bigl[ y_i \log p_i + (1 - y_i) \log (1 - p_i) \bigr]
        + \frac{\alpha}{2} \lVert w \rVert_2^2
        \right],
        \qquad p_i = \sigma(x_i^\top w + b).

    **Three or more classes** (softmax, or multinomial, regression). Each class
    :math:`k` has its own weights :math:`w_k` and intercept :math:`b_k`, the
    rows of :math:`W` and the entries of :math:`b`:

    .. math::

        p_{ik} = \frac{e^{z_{ik}}}{\sum_{j=1}^{K} e^{z_{ij}}},
        \qquad z_{ik} = x_i^\top w_k + b_k .

    With one-hot targets (:math:`y_{ik} = 1` if sample :math:`i` belongs to
    class :math:`k`, else 0), the loss is the penalized average cross-entropy

    .. math::

        L(W, b) = \frac{1}{n} \left[
        -\sum_{i=1}^{n} \sum_{k=1}^{K} y_{ik} \log p_{ik}
        + \frac{\alpha}{2} \lVert W \rVert_F^2
        \right].

    **Relation between the two.** For :math:`K = 2`, softmax gives
    :math:`p_{i2} = \sigma(z_{i2} - z_{i1})`, the sigmoid model with
    :math:`w = w_2 - w_1`, so a single row of parameters is enough. The
    penalties differ: the cheapest softmax weights with that difference are
    :math:`w_2 = -w_1 = w / 2`, whose penalty is half of
    :math:`\lVert w \rVert^2`. A two-class softmax with ``alpha`` therefore
    equals the sigmoid model with ``alpha / 2``. This class uses the sigmoid
    model for two classes, as scikit-learn does.

    **Uniqueness.** Adding the same vector to every :math:`w_k` and the same
    number to every :math:`b_k` leaves all probabilities unchanged. With
    :math:`\alpha > 0` the penalty singles out the weights whose rows sum to
    zero. The intercepts are not penalized, so they remain defined only up to
    a common constant. All solvers start from zero and keep both
    :math:`\sum_k w_k = 0` and :math:`\sum_k b_k = 0`, because the gradients
    sum to zero over the classes.

    **Solvers.** Both losses are convex, so a descent method approaches the
    global minimum, but there is no closed form because setting the gradient to
    zero gives nonlinear equations. Unlike in linear regression, centering the
    data cannot remove the intercept, so weights and intercepts are optimized
    together, starting from zero.

    - ``"lbfgs"`` (default) is a quasi-Newton method: it estimates the
      curvature of the loss from the last few gradients and picks each step
      length with a line search, so it needs no learning rate and typically far
      fewer iterations. See Liu and Nocedal, "On the limited memory BFGS method
      for large scale optimization", *Mathematical Programming* 45 (1989),
      https://doi.org/10.1007/BF01589116.
    - ``"gradient_descent"`` repeats
      :math:`\theta \leftarrow \theta - \eta \nabla L(\theta)` with a fixed
      learning rate :math:`\eta`. It is simpler, but slower and sensitive to
      the scale of the features; with several classes it often needs more than
      the default ``max_iter``.
    - ``"sgd"`` is mini-batch stochastic gradient descent. Each epoch shuffles
      the samples and takes one step per batch :math:`B` of ``batch_size`` of
      them,

      .. math::

          \theta \leftarrow \theta - \eta \left(
          \frac{1}{\lvert B \rvert} \sum_{i \in B} \nabla \ell_i(\theta)
          + \frac{\alpha}{n} \nabla \tfrac{1}{2} \lVert W \rVert^2 \right),

      where :math:`\ell_i` is the log-loss of sample :math:`i` and the penalty
      keeps the :math:`1/n` of the whole data set. A step is much cheaper than
      a full-gradient one on large data. With a constant :math:`\eta` and
      overlapping classes the weights never settle: they keep moving around
      the minimum, by an amount that grows with :math:`\eta`. So it does not
      stop on the gradient norm. The full loss is computed after each epoch,
      and fitting ends once it has not beaten the best loss by ``tol`` for
      ``n_iter_no_change`` epochs in a row.

    On linearly separable data the unpenalized loss has no minimizer (the
    weights grow without bound), so keep ``alpha > 0`` there. Standardizing the
    features helps every solver converge, gradient descent and SGD most of all.

    Parameters
    ----------
    alpha : float, default=1.0
        Regularization strength, finite and ``>= 0``. It weights the penalty
        next to the *sum* of the per-sample losses, as in
        :class:`~mlfs.linear_model.Ridge`. It equals ``1 / C`` in
        scikit-learn's parametrization. ``0`` disables the penalty.
    fit_intercept : bool, default=True
        Whether to fit an intercept. If False, the decision boundary passes
        through the origin.
    solver : {"lbfgs", "gradient_descent", "sgd"}, default="lbfgs"
        Optimization method, described above.
    learning_rate : float, default=0.1
        Step size of ``"gradient_descent"`` and ``"sgd"``. It is used, and
        validated, only by those two solvers.
    max_iter : int, default=1000
        Maximum number of iterations of the solver (epochs for ``"sgd"``).
    tol : float, default=1e-6
        ``"lbfgs"`` and ``"gradient_descent"`` stop when the norm of the
        gradient falls below this value.
        For ``"sgd"`` it is instead the smallest decrease of the loss that
        counts as an improvement. A small ``learning_rate`` makes slow
        progress, so with it a large ``tol`` can stop fitting well before the
        minimum.
    batch_size : int, default=32
        Samples per update of ``"sgd"``; values above the number of samples
        use all of them. Ignored by the other solvers.
    n_iter_no_change : int, default=5
        ``"sgd"`` stops after this many epochs in a row without improvement.
        Ignored by the other solvers.
    random_state : int, numpy.random.Generator or None, default=None
        Shuffles the samples in ``"sgd"``. An int makes ``fit`` reproducible; a
        ``Generator`` is advanced by every fit; ``None`` differs on every call.
        Ignored by the other solvers.

    Attributes
    ----------
    coef_ : ndarray of shape (1, n_features) or (n_classes, n_features)
        Estimated weights. Two classes need a single row, the weights of
        ``classes_[1]``; three or more have one row per class.
    intercept_ : ndarray of shape (1,) or (n_classes,)
        Estimated intercepts, one per row of ``coef_``; zeros if
        ``fit_intercept=False``.
    classes_ : ndarray of shape (n_classes,)
        The sorted class labels.
    n_features_in_ : int
        Number of features seen during ``fit``.
    n_iter_ : int
        Number of iterations run by the solver (epochs for ``"sgd"``).

    Examples
    --------
    >>> from mlfs.linear_model import LogisticRegression
    >>> X = [[-2.0], [-1.0], [1.0], [2.0]]
    >>> model = LogisticRegression().fit(X, [0, 0, 1, 1])
    >>> model.classes_
    array([0, 1])
    >>> model.predict([[-3.0], [3.0]])
    array([0, 1])
    >>> model.predict_proba([[0.0]]).round(3)
    array([[0.5, 0.5]])

    With three classes there is one row of parameters per class:

    >>> X = [[-3.0], [0.0], [3.0]]
    >>> model = LogisticRegression().fit(X, ["low", "mid", "top"])
    >>> model.coef_.shape
    (3, 1)
    >>> model.predict(X)
    array(['low', 'mid', 'top'], dtype='<U3')

    Identical samples carry no information to tell the classes apart:

    >>> model = LogisticRegression().fit([[0.0], [0.0], [0.0]], [0, 1, 2])
    >>> model.predict_proba([[5.0]]).round(3)
    array([[0.333, 0.333, 0.333]])
    """

    coef_: FloatArray
    intercept_: FloatArray
    classes_: NDArray[Any]
    n_features_in_: int
    n_iter_: int

    def __init__(
        self,
        alpha: float = 1.0,
        fit_intercept: bool = True,
        solver: str = "lbfgs",
        learning_rate: float = 0.1,
        max_iter: int = 1000,
        tol: float = 1e-6,
        batch_size: int = 32,
        n_iter_no_change: int = 5,
        random_state: RandomState = None,
    ) -> None:
        self.alpha = alpha
        self.fit_intercept = fit_intercept
        self.solver = solver
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol
        self.batch_size = batch_size
        self.n_iter_no_change = n_iter_no_change
        self.random_state = random_state

    def _check_params(self) -> None:
        """Raise ``ValueError`` if a hyperparameter has an invalid value."""
        # Checking isfinite first also rejects NaN, which would slip through a
        # plain ``alpha < 0`` comparison.
        if not np.isfinite(self.alpha) or self.alpha < 0:
            raise ValueError(f"alpha must be finite and >= 0, got {self.alpha}.")
        if self.solver not in _SOLVERS:
            raise ValueError(
                "solver must be 'lbfgs', 'gradient_descent' or 'sgd', "
                f"got {self.solver!r}."
            )
        if self.solver == "lbfgs":
            check_lbfgs_params(self.max_iter, self.tol)
        elif self.solver == "sgd":
            check_sgd_params(
                self.learning_rate,
                self.batch_size,
                self.max_iter,
                self.tol,
                self.n_iter_no_change,
            )
        else:
            check_gradient_descent_params(self.learning_rate, self.max_iter, self.tol)

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Fit the logistic regression model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data. Scale the features first, above all for
            ``solver="gradient_descent"``, which converges slowly (or diverges)
            on features of very different magnitudes.
        y : array-like of shape (n_samples,)
            Labels. At least two distinct values are required; they may be of
            any sortable type, for example integers or strings.

        Returns
        -------
        self : LogisticRegression
            The fitted estimator.

        Raises
        ------
        ValueError
            If a hyperparameter or the data is invalid, if ``y`` contains
            fewer than two classes, or if gradient descent or SGD diverges.

        Warns
        -----
        ConvergenceWarning
            If ``max_iter`` iterations (epochs for ``"sgd"``) were not enough
            to stop, if the L-BFGS line search can no longer lower the loss, or
            if SGD stopped with a higher loss than it started with.
        """
        self._check_params()
        X_checked, y_checked = check_X_y(X, y, y_numeric=False)
        classes, indices = encode_labels(y_checked)
        if len(classes) < 2:
            raise ValueError(
                f"LogisticRegression needs at least 2 distinct labels in y, got "
                f"{len(classes)}: {classes.tolist()}."
            )

        n_features = X_checked.shape[1]
        # Two classes need only one score, since only the difference between
        # their scores matters: they keep the cheaper sigmoid model.
        loss_gradient: Callable[..., FloatArray]
        loss_and_gradient: Callable[..., tuple[float, FloatArray]]
        if len(classes) == 2:
            n_rows = 1
            targets = indices.astype(np.float64)
            loss_gradient = _gradient
            loss_and_gradient = _loss_and_gradient
        else:
            n_rows = len(classes)
            targets = np.eye(n_rows)[indices]
            loss_gradient = _softmax_gradient
            loss_and_gradient = _softmax_loss_and_gradient
        # Each row holds the weights and then the intercept, optimized together:
        # centering cannot remove the intercept as in linear regression.
        row_length = n_features + 1 if self.fit_intercept else n_features
        initial = np.zeros(n_rows * row_length)

        # The solvers are called directly from fit so that their
        # ConvergenceWarning points at the user's fit(...) line.
        if self.solver == "lbfgs":
            params, self.n_iter_ = lbfgs(
                lambda theta: loss_and_gradient(
                    theta,
                    X_checked,
                    targets,
                    alpha=self.alpha,
                    fit_intercept=self.fit_intercept,
                ),
                initial,
                max_iter=self.max_iter,
                tol=self.tol,
            )
        elif self.solver == "sgd":
            params, self.n_iter_ = sgd(
                lambda theta: loss_and_gradient(
                    theta,
                    X_checked,
                    targets,
                    alpha=self.alpha,
                    fit_intercept=self.fit_intercept,
                )[0],
                lambda theta, batch: _batch_gradient(
                    theta,
                    batch,
                    X_checked,
                    targets,
                    gradient=loss_gradient,
                    alpha=self.alpha,
                    fit_intercept=self.fit_intercept,
                ),
                initial,
                X_checked.shape[0],
                learning_rate=self.learning_rate,
                batch_size=self.batch_size,
                max_iter=self.max_iter,
                tol=self.tol,
                n_iter_no_change=self.n_iter_no_change,
                rng=check_random_state(self.random_state),
            )
        else:
            params, self.n_iter_ = gradient_descent(
                lambda theta: loss_gradient(
                    theta,
                    X_checked,
                    targets,
                    alpha=self.alpha,
                    fit_intercept=self.fit_intercept,
                ),
                initial,
                learning_rate=self.learning_rate,
                max_iter=self.max_iter,
                tol=self.tol,
            )

        theta = params.reshape(n_rows, row_length)
        self.coef_ = theta[:, :n_features]
        self.intercept_ = (
            theta[:, n_features] if self.fit_intercept else np.zeros(n_rows)
        )
        self.classes_ = classes
        self.n_features_in_ = n_features
        return self

    def decision_function(self, X: ArrayLike) -> FloatArray:
        r"""Return the linear scores :math:`z = XW^\top + b` of each sample.

        With two classes there is a single score, positive when ``classes_[1]``
        is more likely than ``classes_[0]``. With more classes there is one
        score per class, and a larger score means a more likely class.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to score.

        Returns
        -------
        z : ndarray of shape (n_samples,) or (n_samples, n_classes)
            The scores: log-odds for two classes, logits otherwise.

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
        scores: FloatArray = X_checked @ self.coef_.T + self.intercept_
        return scores[:, 0] if len(self.classes_) == 2 else scores

    def predict_proba(self, X: ArrayLike) -> FloatArray:
        """Estimate the probability of each class for ``X``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to predict.

        Returns
        -------
        proba : ndarray of shape (n_samples, n_classes)
            Column ``k`` is the probability of ``classes_[k]``. Each row sums
            to 1.

        Raises
        ------
        NotFittedError
            If the model has not been fitted.
        ValueError
            If ``X`` is invalid or has a different number of features than
            the data seen during ``fit``.
        """
        z = self.decision_function(X)
        if z.ndim == 2:
            return _softmax(z)
        # sigmoid(-z) is 1 - sigmoid(z) computed without cancellation, which
        # keeps tiny probabilities accurate when |z| is large.
        proba: FloatArray = np.column_stack([_sigmoid(-z), _sigmoid(z)])
        return proba

    def predict(self, X: ArrayLike) -> NDArray[Any]:
        """Predict class labels for ``X``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to predict.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            The predicted labels, taken from ``classes_``. When several
            classes tie for the highest score, the first of them in
            ``classes_`` wins.

        Raises
        ------
        NotFittedError
            If the model has not been fitted.
        ValueError
            If ``X`` is invalid or has a different number of features than
            the data seen during ``fit``.
        """
        # The most likely class is the one with the highest score, so the
        # probabilities are not needed. With a single score, that means > 0.
        z = self.decision_function(X)
        best = z.argmax(axis=1) if z.ndim == 2 else (z > 0).astype(np.intp)
        labels: NDArray[Any] = self.classes_[best]
        return labels
