"""Standardization of features to zero mean and unit variance."""

from typing import Self

import numpy as np

from mlfs._typing import ArrayLike, FloatArray
from mlfs.base import BaseTransformer, check_is_fitted
from mlfs.utils.validation import check_array, check_n_features

__all__ = ["StandardScaler"]


def _check_flag(name: str, value: object) -> None:
    """Raise ``ValueError`` unless ``value`` is a real boolean."""
    # ``1`` and ``"yes"`` would silently work as truthy flags, which hides
    # typos such as ``with_std="False"`` (a non-empty string is truthy).
    if not isinstance(value, bool | np.bool_):
        raise ValueError(f"{name} must be a bool, got {value!r}.")


class StandardScaler(BaseTransformer):
    r"""Standardize features by removing the mean and scaling to unit variance.

    Every feature (column) is transformed on its own into its *z-score*,

    .. math::

        z = \frac{x - \mu}{\sigma} ,

    where :math:`\mu` is the mean and :math:`\sigma` the standard deviation of
    that feature in the training data. The statistics use the population
    (biased) variance, the one scikit-learn uses:

    .. math::

        \mu = \frac{1}{n} \sum_{i=1}^{n} x_i , \qquad
        \sigma^2 = \frac{1}{n} \sum_{i=1}^{n} (x_i - \mu)^2 .

    The variance is computed in two passes (first the mean, then the squared
    deviations from it). The one-pass formula :math:`E[x^2] - E[x]^2` subtracts
    two nearly equal numbers when the mean is large compared to the spread,
    and loses all significant digits.

    **Why scale features?** Many algorithms treat features as if they were
    comparable:

    * Distance-based models such as k-nearest neighbors and k-means add up
      squared differences, so a feature measured in grams drowns out one
      measured in metres.
    * Gradient descent converges slowly when features have very different
      scales, because the loss is then a long, narrow valley: the step size
      must be small enough for the steep direction, which makes progress along
      the flat one tiny.
    * L2 penalties (ridge, regularized logistic regression) shrink all weights
      with the same strength, which is only fair when the features are on the
      same scale.

    **Constant features.** A feature with zero variance cannot be divided by
    its standard deviation, so its scale is set to 1 and it is mapped to 0
    instead of NaN. Exact comparison with zero is not enough: the computed mean
    of a constant column such as ``[0.1, 0.1, 0.1]`` is off by one rounding
    error, so the computed variance is a tiny positive number (about
    :math:`10^{-34}`) and dividing by its square root would blow up rounding
    noise into values of order 1. Following scikit-learn, a feature is treated
    as constant when its variance is within the rounding error of the
    two-pass algorithm (Chan, Golub and LeVeque, 1983):

    .. math::

        \sigma^2 \le n \varepsilon \sigma^2 + (n \mu \varepsilon)^2 ,

    with :math:`\varepsilon` the float64 machine epsilon.

    Parameters
    ----------
    with_mean : bool, default=True
        If True, center the data (subtract the mean) in ``transform``.
    with_std : bool, default=True
        If True, scale the data to unit standard deviation in ``transform``.

    Attributes
    ----------
    mean_ : ndarray of shape (n_features,) or None
        Per-feature mean of the training data. ``None`` only if both
        ``with_mean`` and ``with_std`` are False. It is also stored when only
        ``with_std`` is True, because the variance needs it.
    var_ : ndarray of shape (n_features,) or None
        Per-feature population variance (``ddof=0``) of the training data.
        ``None`` if ``with_std`` is False.
    scale_ : ndarray of shape (n_features,) or None
        Per-feature standard deviation, with 1 in place of (numerically) zero
        values. ``None`` if ``with_std`` is False.
    n_features_in_ : int
        Number of features seen during ``fit``.
    n_samples_seen_ : int
        Number of samples seen during ``fit``.

    Examples
    --------
    The column ``[1, 2, 3]`` has mean 2 and variance 2/3; the constant column
    is only centered:

    >>> from mlfs.preprocessing import StandardScaler
    >>> X = [[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]]
    >>> scaler = StandardScaler().fit(X)
    >>> scaler.mean_
    array([2., 5.])
    >>> scaler.var_.round(3)
    array([0.667, 0.   ])
    >>> scaler.scale_.round(3)
    array([0.816, 1.   ])
    >>> Z = scaler.transform(X)
    >>> Z.round(3)
    array([[-1.225,  0.   ],
           [ 0.   ,  0.   ],
           [ 1.225,  0.   ]])
    >>> scaler.inverse_transform(Z).round(3)
    array([[1., 5.],
           [2., 5.],
           [3., 5.]])
    """

    mean_: FloatArray | None
    var_: FloatArray | None
    scale_: FloatArray | None
    n_features_in_: int
    n_samples_seen_: int

    def __init__(self, with_mean: bool = True, with_std: bool = True) -> None:
        self.with_mean = with_mean
        self.with_std = with_std

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> Self:
        """Compute the mean and standard deviation of each feature.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : None
            Ignored; present for API consistency.

        Returns
        -------
        self : StandardScaler
            The fitted scaler.

        Raises
        ------
        ValueError
            If ``with_mean`` or ``with_std`` is not a bool, or if ``X`` is
            invalid (wrong shape, empty, NaN or infinite values).
        """
        _check_flag("with_mean", self.with_mean)
        _check_flag("with_std", self.with_std)
        X_checked = check_array(X)
        n_samples, n_features = X_checked.shape

        self.mean_ = None
        self.var_ = None
        self.scale_ = None
        # What transform/inverse_transform apply. Kept apart from the public
        # attributes because mean_ exists whenever the variance was computed,
        # even if the user asked not to center.
        self._shift: FloatArray | None = None
        self._divisor: FloatArray | None = None

        if self.with_mean or self.with_std:
            mean = X_checked.mean(axis=0)
            self.mean_ = mean
            if self.with_mean:
                self._shift = mean
        if self.with_std:
            # Two passes: deviations from the mean, then their mean square.
            var = np.mean((X_checked - mean) ** 2, axis=0)
            eps = np.finfo(np.float64).eps
            constant = var <= n_samples * eps * var + (n_samples * mean * eps) ** 2
            scale = np.where(constant, 1.0, np.sqrt(var))
            self.var_ = var
            self.scale_ = scale
            self._divisor = scale

        self.n_features_in_ = n_features
        self.n_samples_seen_ = n_samples
        return self

    def transform(self, X: ArrayLike) -> FloatArray:
        """Standardize ``X`` with the statistics learned in ``fit``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Data to transform.

        Returns
        -------
        X_new : ndarray of shape (n_samples, n_features)
            ``(X - mean_) / scale_``, applying each step only if its flag is
            on. ``X`` itself is not modified.

        Raises
        ------
        NotFittedError
            If the scaler has not been fitted.
        ValueError
            If ``X`` is invalid or has a different number of features than
            the training data.
        """
        check_is_fitted(self)
        X_checked = check_array(X)
        check_n_features(X_checked, self.n_features_in_)
        # Out-of-place operations: the caller's array is never modified.
        if self._shift is not None:
            X_checked = X_checked - self._shift
        if self._divisor is not None:
            X_checked = X_checked / self._divisor
        return X_checked

    def inverse_transform(self, X: ArrayLike) -> FloatArray:
        """Undo :meth:`transform`, mapping standardized data back to the original.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Standardized data.

        Returns
        -------
        X_original : ndarray of shape (n_samples, n_features)
            ``X * scale_ + mean_``, applying each step only if its flag is on.
            ``X`` itself is not modified.

        Raises
        ------
        NotFittedError
            If the scaler has not been fitted.
        ValueError
            If ``X`` is invalid or has a different number of features than
            the training data.
        """
        check_is_fitted(self)
        X_checked = check_array(X)
        check_n_features(X_checked, self.n_features_in_)
        if self._divisor is not None:
            X_checked = X_checked * self._divisor
        if self._shift is not None:
            X_checked = X_checked + self._shift
        return X_checked
