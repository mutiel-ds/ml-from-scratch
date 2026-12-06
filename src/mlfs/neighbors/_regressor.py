"""k-nearest-neighbors regressor."""

from typing import Self

import numpy as np

from mlfs._typing import ArrayLike, FloatArray
from mlfs.base import BaseRegressor
from mlfs.neighbors._common import _NeighborsMixin
from mlfs.utils.validation import check_X_y

__all__ = ["KNeighborsRegressor"]


class KNeighborsRegressor(_NeighborsMixin, BaseRegressor):
    r"""Regressor averaging the targets of the k nearest training samples.

    A query point :math:`x` is compared with every training sample using the
    Minkowski distance

    .. math::

        d(x, x') = \Bigl( \sum_{f=1}^{F} |x_f - x'_f|^p \Bigr)^{1/p},

    which is the Manhattan distance for :math:`p = 1` and the Euclidean
    distance for :math:`p = 2`. With :math:`N_k(x)` the :math:`k` training
    samples closest to :math:`x`, the prediction is the weighted mean of
    their targets:

    .. math::

        \hat{y}(x) =
        \frac{\sum_{i \in N_k(x)} w_i \, y_i}{\sum_{i \in N_k(x)} w_i},

    with :math:`w_i = 1` for ``weights="uniform"`` and
    :math:`w_i = 1 / d(x, x_i)` for ``weights="distance"``. If a query
    coincides with training samples (distance 0), only those count, with
    equal weights.

    The prediction is piecewise constant (uniform weights) and never leaves
    the range of the training targets. Because the method relies on distances,
    features should be on comparable scales: standardize them first.

    Parameters
    ----------
    n_neighbors : int, default=5
        Number of neighbors, an integer ``>= 1`` and at most the number of
        training samples.
    weights : {"uniform", "distance"}, default="uniform"
        How neighbors are weighted: equally, or by inverse distance.
    p : float, default=2
        Power of the Minkowski distance, finite and ``>= 1``.

    Attributes
    ----------
    y_fit_ : ndarray of shape (n_samples,)
        The training targets.
    X_fit_ : ndarray of shape (n_samples, n_features)
        A copy of the training data.
    n_samples_fit_ : int
        Number of training samples.
    n_features_in_ : int
        Number of features seen during ``fit``.

    Notes
    -----
    Among training samples at equal distance, the one with the lower index
    comes first, so results are deterministic.

    Examples
    --------
    >>> from mlfs.neighbors import KNeighborsRegressor
    >>> X = [[0.0], [1.0], [2.0], [3.0]]
    >>> y = [0.0, 1.0, 4.0, 9.0]
    >>> model = KNeighborsRegressor(n_neighbors=2).fit(X, y)

    The two samples closest to 1.4 are 1.0 and 2.0, so the prediction is the
    mean of 1 and 4:

    >>> model.predict([[1.4]])
    array([2.5])

    With inverse-distance weights the closer sample counts more: the weights
    are 1 / 0.4 and 1 / 0.6, giving (2.5 * 1 + 1.667 * 4) / 4.167 = 2.2.

    >>> model = KNeighborsRegressor(n_neighbors=2, weights="distance").fit(X, y)
    >>> model.predict([[1.4]]).round(3)
    array([2.2])
    """

    y_fit_: FloatArray

    def __init__(
        self,
        n_neighbors: int = 5,
        weights: str = "uniform",
        p: float = 2,
    ) -> None:
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.p = p

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Store the training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : array-like of shape (n_samples,)
            Target values.

        Returns
        -------
        self : KNeighborsRegressor
            The fitted estimator.

        Raises
        ------
        ValueError
            If a hyperparameter or the data is invalid, or if ``n_neighbors``
            is larger than the number of samples.
        """
        self._check_params()
        X_checked, y_checked = check_X_y(X, y)
        self._store_training_data(X_checked)
        self.y_fit_ = y_checked.copy()
        return self

    def predict(self, X: ArrayLike) -> FloatArray:
        """Predict the target of each row of ``X``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to predict.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            The (weighted) mean target of the nearest neighbors.

        Raises
        ------
        NotFittedError
            If the model has not been fitted.
        ValueError
            If ``X`` is invalid or has a different number of features than
            the data seen during ``fit``.
        """
        weights, indices = self._query(X)
        y_pred: FloatArray = np.einsum("qk,qk->q", weights, self.y_fit_[indices])
        return y_pred / weights.sum(axis=1)
