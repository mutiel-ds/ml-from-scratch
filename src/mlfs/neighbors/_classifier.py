"""k-nearest-neighbors classifier."""

from typing import Any, Self

import numpy as np

from mlfs._typing import ArrayLike, FloatArray, NDArray
from mlfs.base import BaseClassifier
from mlfs.neighbors._common import _NeighborsMixin
from mlfs.utils.validation import check_X_y

__all__ = ["KNeighborsClassifier"]


class KNeighborsClassifier(_NeighborsMixin, BaseClassifier):
    r"""Classifier voting among the k nearest training samples.

    A query point :math:`x` is compared with every training sample using the
    Minkowski distance

    .. math::

        d(x, x') = \Bigl( \sum_{f=1}^{F} |x_f - x'_f|^p \Bigr)^{1/p},

    which is the Manhattan distance for :math:`p = 1` and the Euclidean
    distance for :math:`p = 2`. Let :math:`N_k(x)` be the :math:`k` training
    samples closest to :math:`x`. Each of them casts a vote of weight
    :math:`w_i` for its class, and the probability of class :math:`c` is the
    share of the total weight it collects:

    .. math::

        P(y = c \mid x) =
        \frac{\sum_{i \in N_k(x)} w_i \, \mathbf{1}[y_i = c]}
             {\sum_{i \in N_k(x)} w_i},

    where :math:`w_i = 1` (majority vote) for ``weights="uniform"`` and
    :math:`w_i = 1 / d(x, x_i)` for ``weights="distance"``. The prediction is
    the class with the highest probability. If a query coincides with training
    samples (distance 0), only those vote, with equal weights.

    There is no training beyond storing the data: all the work happens at
    prediction time, with a cost proportional to the number of training
    samples. Because the method relies on distances, features should be on
    comparable scales: standardize them first.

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
    classes_ : ndarray of shape (n_classes,)
        The sorted class labels.
    y_fit_ : ndarray of shape (n_samples,)
        The training labels as indices into ``classes_``.
    X_fit_ : ndarray of shape (n_samples, n_features)
        A copy of the training data.
    n_samples_fit_ : int
        Number of training samples.
    n_features_in_ : int
        Number of features seen during ``fit``.

    Notes
    -----
    Ties are resolved deterministically. Among training samples at equal
    distance, the one with the lower index comes first. When several classes
    receive the same total weight, the one that comes first in ``classes_``
    wins, as with ``np.argmax`` and in scikit-learn.

    Examples
    --------
    >>> from mlfs.neighbors import KNeighborsClassifier
    >>> X = [[0.0], [1.0], [2.0], [3.0]]
    >>> model = KNeighborsClassifier(n_neighbors=3).fit(X, [0, 0, 1, 1])
    >>> model.predict([[0.4], [2.6]])
    array([0, 1])

    The three samples closest to 1.2 are 1.0, 2.0 and 0.0, with labels 0, 1
    and 0, so the vote is two to one:

    >>> model.predict_proba([[1.2]]).round(3)
    array([[0.667, 0.333]])
    >>> distances, indices = model.kneighbors([[1.2]])
    >>> distances.round(3)
    array([[0.2, 0.8, 1.2]])
    >>> indices
    array([[1, 2, 0]])
    """

    classes_: NDArray[Any]
    y_fit_: NDArray[np.intp]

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
            Labels, of any sortable type, for example integers or strings. A
            single class is allowed.

        Returns
        -------
        self : KNeighborsClassifier
            The fitted estimator.

        Raises
        ------
        ValueError
            If a hyperparameter or the data is invalid, or if ``n_neighbors``
            is larger than the number of samples.
        """
        self._check_params()
        X_checked, y_checked = check_X_y(X, y, y_numeric=False)
        # np.unique would silently treat NaN as one more class label.
        if y_checked.dtype.kind == "f" and not np.all(np.isfinite(y_checked)):
            raise ValueError("y contains NaN or infinite values.")
        self._store_training_data(X_checked)
        self.classes_, self.y_fit_ = np.unique(y_checked, return_inverse=True)
        return self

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
        weights, indices = self._query(X)
        # One-hot votes of shape (n_queries, k, n_classes), weighted and summed
        # over the neighbors.
        votes = np.eye(len(self.classes_))[self.y_fit_[indices]]
        totals = np.einsum("qk,qkc->qc", weights, votes)
        proba: FloatArray = totals / weights.sum(axis=1, keepdims=True)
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
            The predicted labels, taken from ``classes_``.

        Raises
        ------
        NotFittedError
            If the model has not been fitted.
        ValueError
            If ``X`` is invalid or has a different number of features than
            the data seen during ``fit``.
        """
        proba = self.predict_proba(X)  # also checks that the model is fitted
        # argmax returns the first maximum, which is the tie-breaking rule.
        labels: NDArray[Any] = self.classes_[proba.argmax(axis=1)]
        return labels
