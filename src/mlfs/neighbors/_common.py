"""Brute-force neighbor search shared by the k-nearest-neighbors estimators."""

from numbers import Real
from typing import Any, Literal, overload

import numpy as np

from mlfs._typing import ArrayLike, FloatArray, NDArray
from mlfs.base import check_is_fitted
from mlfs.utils.validation import check_array, check_n_features

__all__: list[str] = []

_WEIGHTS = ("uniform", "distance")


def _check_n_neighbors(n_neighbors: Any) -> None:
    """Raise ``ValueError`` unless ``n_neighbors`` is an integer ``>= 1``."""
    # bool is a subclass of int, but ``n_neighbors=True`` is certainly a mistake.
    if (
        isinstance(n_neighbors, bool)
        or not isinstance(n_neighbors, int | np.integer)
        or n_neighbors < 1
    ):
        raise ValueError(f"n_neighbors must be an integer >= 1, got {n_neighbors!r}.")


def _check_params(n_neighbors: Any, weights: Any, p: Any) -> None:
    """Raise ``ValueError`` if a hyperparameter has an invalid value."""
    _check_n_neighbors(n_neighbors)
    if weights not in _WEIGHTS:
        raise ValueError(f"weights must be one of {_WEIGHTS}, got {weights!r}.")
    if isinstance(p, bool) or not isinstance(p, Real):
        raise ValueError(f"p must be a real number >= 1, got {p!r}.")
    # Checking isfinite first also rejects NaN, which would slip through a
    # plain ``p < 1`` comparison.
    if not np.isfinite(p) or p < 1:
        raise ValueError(f"p must be finite and >= 1, got {p}.")


def _minkowski_distances(Q: FloatArray, X: FloatArray, p: float) -> FloatArray:
    r"""Return the matrix of Minkowski distances between the rows of two arrays.

    Parameters
    ----------
    Q : ndarray of shape (n_queries, n_features)
        Query points.
    X : ndarray of shape (n_train, n_features)
        Training points.
    p : float
        Power of the Minkowski distance.

    Returns
    -------
    D : ndarray of shape (n_queries, n_train)
        ``D[i, j]`` is :math:`(\sum_f |Q_{if} - X_{jf}|^p)^{1/p}`.
    """
    # Accumulating one feature at a time keeps memory at O(n_queries * n_train)
    # instead of the O(n_queries * n_train * n_features) of a full broadcast.
    # For p=2 the usual BLAS shortcut ``||q||^2 - 2 q.x + ||x||^2`` would be
    # faster, but it suffers from cancellation: a query identical to a training
    # point can come out at distance ~1e-8 instead of exactly 0, which breaks
    # the exact-match rule of ``weights="distance"``. Differences are exact.
    total = np.zeros((Q.shape[0], X.shape[0]))
    for f in range(Q.shape[1]):
        total += np.abs(Q[:, [f]] - X[:, f]) ** p
    distances: FloatArray = total ** (1.0 / p)
    return distances


def _k_smallest(D: FloatArray, k: int) -> tuple[FloatArray, NDArray[np.intp]]:
    """Pick the ``k`` smallest entries of each row of ``D``, sorted ascending.

    Ties are broken by column index (the lower training index wins), both when
    choosing which entries are kept and when ordering them, so the result is
    deterministic. ``np.argpartition`` alone would pick an arbitrary subset
    among entries tied with the ``k``-th smallest.

    Parameters
    ----------
    D : ndarray of shape (n_queries, n_train)
        Distances, with ``k <= n_train``.
    k : int
        Number of entries to keep per row.

    Returns
    -------
    distances : ndarray of shape (n_queries, k)
    indices : ndarray of shape (n_queries, k)
        Column indices of the kept entries in ``D``.
    """
    n_queries = D.shape[0]
    # A partial sort finds the k-th smallest value of every row in O(n_train).
    kth = np.partition(D, k - 1, axis=1)[:, [k - 1]]
    smaller = kth > D
    tied = kth == D
    # All entries below the k-th value are kept; the remaining slots go to the
    # first tied entries, which cumsum counts in column order.
    n_tied_kept = k - smaller.sum(axis=1, keepdims=True)
    keep = smaller | (tied & (np.cumsum(tied, axis=1) <= n_tied_kept))
    # nonzero lists the columns of each row in increasing order, and every row
    # has exactly k of them, so the reshape is safe.
    indices = np.nonzero(keep)[1].reshape(n_queries, k)
    distances = np.take_along_axis(D, indices, axis=1)
    # Stable sort: equal distances stay in increasing index order.
    order = np.argsort(distances, axis=1, kind="stable")
    return (
        np.take_along_axis(distances, order, axis=1),
        np.take_along_axis(indices, order, axis=1),
    )


def _neighbor_weights(distances: FloatArray, weights: str) -> FloatArray:
    """Return the weight of each neighbor, with the shape of ``distances``.

    ``"uniform"`` gives every neighbor weight 1. ``"distance"`` gives
    ``1 / distance``, except for a query at distance zero from one or more
    training points: those points share all the weight and the others get none.
    """
    if weights == "uniform":
        return np.ones_like(distances)
    exact = distances == 0
    # Replacing zeros before dividing avoids a division-by-zero warning.
    inverse = 1.0 / np.where(exact, 1.0, distances)
    has_exact = exact.any(axis=1, keepdims=True)
    result: FloatArray = np.where(has_exact, exact.astype(np.float64), inverse)
    return result


class _NeighborsMixin:
    """Fitting state and neighbor queries shared by both estimators."""

    n_neighbors: int
    weights: str
    p: float
    X_fit_: FloatArray
    n_samples_fit_: int
    n_features_in_: int

    def _check_params(self) -> None:
        _check_params(self.n_neighbors, self.weights, self.p)

    def _store_training_data(self, X: FloatArray) -> None:
        """Validate ``n_neighbors`` against the sample count and keep a copy."""
        if self.n_neighbors > X.shape[0]:
            raise ValueError(
                f"n_neighbors={self.n_neighbors} must be <= n_samples="
                f"{X.shape[0]}: there are not enough training samples."
            )
        # check_array may return the caller's own array, so copy it: later
        # changes to that array must not alter the fitted model.
        self.X_fit_ = X.copy()
        self.n_samples_fit_ = X.shape[0]
        self.n_features_in_ = X.shape[1]

    @overload
    def kneighbors(
        self,
        X: ArrayLike | None = ...,
        n_neighbors: int | None = ...,
        return_distance: Literal[True] = ...,
    ) -> tuple[FloatArray, NDArray[np.intp]]: ...
    @overload
    def kneighbors(
        self,
        X: ArrayLike | None = ...,
        n_neighbors: int | None = ...,
        *,
        return_distance: Literal[False],
    ) -> NDArray[np.intp]: ...
    def kneighbors(
        self,
        X: ArrayLike | None = None,
        n_neighbors: int | None = None,
        return_distance: bool = True,
    ) -> tuple[FloatArray, NDArray[np.intp]] | NDArray[np.intp]:
        """Find the nearest training samples of each query point.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features), optional
            Query points. If None, the neighbors of every training sample are
            returned, and each sample is excluded from its own neighbors.
        n_neighbors : int, optional
            Number of neighbors. Defaults to the ``n_neighbors`` of the
            estimator.
        return_distance : bool, default=True
            Whether to return the distances along with the indices.

        Returns
        -------
        distances : ndarray of shape (n_queries, n_neighbors)
            Distances to the neighbors, sorted in increasing order. Only
            returned if ``return_distance`` is True.
        indices : ndarray of shape (n_queries, n_neighbors)
            Row indices in the training data of the neighbors. Training samples
            at equal distance are ordered by increasing index, and that same
            rule decides which of them are kept at the cutoff.

        Raises
        ------
        NotFittedError
            If the model has not been fitted.
        ValueError
            If ``X`` is invalid or has a different number of features than
            the data seen during ``fit``, or if ``n_neighbors`` is not an
            integer between 1 and the number of training samples (one less
            when ``X`` is None).
        """
        check_is_fitted(self)  # type: ignore[arg-type]
        k = self.n_neighbors if n_neighbors is None else n_neighbors
        _check_n_neighbors(k)
        if X is None:
            queries = self.X_fit_
            available = self.n_samples_fit_ - 1
        else:
            queries = check_array(X)
            check_n_features(queries, self.n_features_in_)
            available = self.n_samples_fit_
        if k > available:
            raise ValueError(
                f"n_neighbors={k} must be <= {available}, the number of "
                f"training samples available as neighbors."
            )

        D = _minkowski_distances(queries, self.X_fit_, self.p)
        if X is None:
            # A sample is not its own neighbor.
            np.fill_diagonal(D, np.inf)
        distances, indices = _k_smallest(D, k)
        if return_distance:
            return distances, indices
        return indices

    def _query(self, X: ArrayLike) -> tuple[FloatArray, NDArray[np.intp]]:
        """Return the neighbor weights and indices used by ``predict``."""
        distances, indices = self.kneighbors(X)
        return _neighbor_weights(distances, self.weights), indices
