"""K-means clustering with Lloyd's algorithm and k-means++ seeding."""

from typing import Any, Literal, Self

import numpy as np

from mlfs._typing import ArrayLike, FloatArray, NDArray, RandomState
from mlfs.base import BaseClusterer, check_is_fitted
from mlfs.utils.validation import check_array, check_n_features, check_random_state

__all__ = ["KMeans"]

_INIT_METHODS = ("k-means++", "random")


def _squared_distances(X: FloatArray, centers: FloatArray) -> FloatArray:
    r"""Return the ``(n_samples, n_clusters)`` matrix of squared distances.

    Uses the expansion :math:`\lVert x - c \rVert^2 = \lVert x \rVert^2
    - 2 x^\top c + \lVert c \rVert^2`, which turns the whole matrix into one
    matrix product instead of materializing an ``(n, k, d)`` difference
    tensor. The expansion can give tiny negative values through cancellation,
    so the result is clipped at 0.
    """
    d2: FloatArray = (
        np.einsum("ij,ij->i", X, X)[:, None]
        - 2.0 * (X @ centers.T)
        + np.einsum("ij,ij->i", centers, centers)[None, :]
    )
    return np.maximum(d2, 0.0, out=d2)


def _inertia(X: FloatArray, centers: FloatArray, labels: NDArray[np.int64]) -> float:
    """Sum of squared distances to the assigned centers, computed directly.

    The direct difference is exact where the expansion above would lose
    digits, and this is the number reported to the user.
    """
    return float(np.sum((X - centers[labels]) ** 2))


def _check_int(name: str, value: Any, minimum: int) -> None:
    # bool is a subclass of int, but ``n_init=True`` is almost surely a mistake.
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        raise ValueError(f"{name} must be an int, got {value!r}.")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}.")


class KMeans(BaseClusterer):
    r"""K-means clustering (Lloyd's algorithm with k-means++ seeding).

    Partitions :math:`n` samples into :math:`k` clusters by minimizing the
    *inertia*, the within-cluster sum of squared distances to the cluster
    centers :math:`\mu_1, \dots, \mu_k`:

    .. math::

        J(\mu, z) = \sum_{i=1}^{n} \lVert x_i - \mu_{z_i} \rVert_2^2 ,

    where :math:`z_i \in \{1, \dots, k\}` is the cluster of sample :math:`i`.
    Minimizing :math:`J` jointly over the assignments and the centers is
    NP-hard, but it is easy over each one separately, and Lloyd's algorithm
    alternates the two:

    1. **Assignment.** With the centers fixed, each sample goes to its nearest
       center, :math:`z_i = \arg\min_j \lVert x_i - \mu_j \rVert^2`. This
       minimizes each term of :math:`J` on its own, so :math:`J` cannot
       increase.
    2. **Update.** With the assignments fixed, each center moves to the mean
       of its cluster,

       .. math::

           \mu_j = \frac{1}{|C_j|} \sum_{i \in C_j} x_i ,

       because the mean is the unique minimizer of
       :math:`\sum_{i \in C_j} \lVert x_i - \mu \rVert^2` (set the gradient
       :math:`2\sum_i (\mu - x_i)` to zero). So :math:`J` cannot increase here
       either.

    :math:`J` never increases and there are finitely many partitions, so the
    algorithm converges, but only to a *local* minimum that depends on the
    starting centers. Two defenses are used: smart seeding and restarts.

    **k-means++ seeding** (Arthur & Vassilvitskii, 2007). The first center is
    a uniformly random sample. Every next center is a sample drawn with
    probability proportional to its squared distance to the nearest center
    chosen so far,

    .. math::

        P(x_i) = \frac{D(x_i)^2}{\sum_{l} D(x_l)^2},
        \qquad D(x) = \min_{j \text{ chosen}} \lVert x - \mu_j \rVert ,

    which spreads the seeds out. In expectation the resulting inertia is
    within :math:`O(\log k)` of the optimum. This is the plain version of the
    paper; scikit-learn uses a greedy variant that tries several candidates
    per step and keeps the best, so random seeding cannot reproduce
    scikit-learn's results exactly.

    Parameters
    ----------
    n_clusters : int, default=8
        Number of clusters, between 1 and ``n_samples``.
    init : {"k-means++", "random"} or array-like of shape (n_clusters, n_features)
        How the starting centers are chosen. ``"k-means++"`` is described
        above. ``"random"`` picks ``n_clusters`` distinct training points
        uniformly at random. An array gives the starting centers explicitly;
        then a single run is made and ``n_init`` is ignored, since every run
        would be identical.
    n_init : int, default=10
        Number of independent initializations. The run with the lowest
        inertia is kept. Ignored when ``init`` is an array.
    max_iter : int, default=300
        Maximum number of Lloyd iterations per run.
    tol : float, default=1e-4
        Relative tolerance, finite and ``>= 0``. A run stops when the summed
        squared movement of the centers in one iteration is at most
        ``tol * mean(var(X, axis=0))``, or earlier if the assignments stop
        changing. Scaling by the mean feature variance makes ``tol`` the same
        regardless of the units of ``X`` (scikit-learn's convention).
    random_state : int, numpy.random.Generator or None, default=None
        Seed of the random number generator. All initializations draw from
        the same generator, so a fixed seed gives identical results.

    Attributes
    ----------
    cluster_centers_ : ndarray of shape (n_clusters, n_features)
        Final centers of the best run.
    labels_ : ndarray of shape (n_samples,)
        Index of the center closest to each training sample.
    inertia_ : float
        Sum of squared distances of the training samples to their center.
    n_iter_ : int
        Number of Lloyd iterations of the best run.
    n_features_in_ : int
        Number of features seen during ``fit``.

    Notes
    -----
    If a cluster loses all its points during an iteration, its center is
    moved to the training point farthest from its own current center (taking
    only points whose cluster keeps at least one other point), so a run never
    produces NaN. With several empty clusters this is repeated, each time on
    the updated assignment.

    With ``init="k-means++"`` or ``"random"``, ``fit`` raises ``ValueError``
    if ``X`` has fewer distinct points than ``n_clusters``.

    The squared distances use the expansion
    :math:`\lVert x \rVert^2 - 2 x^\top c + \lVert c \rVert^2` for speed, so
    ``transform`` returns values that are accurate to about
    :math:`10^{-8}` relative to the data scale rather than exactly 0 at a
    center.

    Examples
    --------
    >>> import numpy as np
    >>> from mlfs.cluster import KMeans
    >>> X = [[0, 0], [0, 2], [10, 10], [10, 12]]
    >>> model = KMeans(n_clusters=2, init=[[0, 0], [10, 10]]).fit(X)
    >>> model.labels_
    array([0, 0, 1, 1])
    >>> model.cluster_centers_
    array([[ 0.,  1.],
           [10., 11.]])
    >>> model.inertia_
    4.0
    >>> model.predict([[1, 1], [9, 11]])
    array([0, 1])
    """

    cluster_centers_: FloatArray
    labels_: NDArray[np.int64]
    inertia_: float
    n_iter_: int
    n_features_in_: int

    def __init__(
        self,
        n_clusters: int = 8,
        init: Literal["k-means++", "random"] | ArrayLike = "k-means++",
        n_init: int = 10,
        max_iter: int = 300,
        tol: float = 1e-4,
        random_state: RandomState = None,
    ) -> None:
        self.n_clusters = n_clusters
        self.init = init
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    # -- validation ---------------------------------------------------------

    def _check_params(self) -> FloatArray | None:
        """Validate hyperparameters; return the explicit ``init`` array if any."""
        _check_int("n_clusters", self.n_clusters, 1)
        _check_int("n_init", self.n_init, 1)
        _check_int("max_iter", self.max_iter, 1)
        # isfinite first: ``nan < 0`` is False and would slip through.
        if (
            isinstance(self.tol, bool)
            or not isinstance(self.tol, int | float | np.integer | np.floating)
            or not np.isfinite(self.tol)
            or self.tol < 0
        ):
            raise ValueError(f"tol must be a finite number >= 0, got {self.tol!r}.")
        if isinstance(self.init, str):
            if self.init not in _INIT_METHODS:
                raise ValueError(
                    f"init must be one of {_INIT_METHODS} or an array of "
                    f"starting centers, got {self.init!r}."
                )
            return None
        init = check_array(self.init)
        if init.shape[0] != self.n_clusters:
            raise ValueError(
                f"init has {init.shape[0]} centers but n_clusters={self.n_clusters}."
            )
        return init

    # -- initialization -----------------------------------------------------

    @staticmethod
    def _kmeans_plus_plus(
        X: FloatArray, n_clusters: int, rng: np.random.Generator
    ) -> FloatArray:
        """Seed with k-means++ (Arthur & Vassilvitskii, 2007)."""
        n_samples = X.shape[0]
        centers = np.empty((n_clusters, X.shape[1]))
        centers[0] = X[rng.integers(n_samples)]
        # Direct differences rather than the expansion: a chosen point must
        # have distance exactly 0, or it could be drawn again.
        d2 = np.sum((X - centers[0]) ** 2, axis=1)
        for j in range(1, n_clusters):
            # d2.sum() > 0 because there are at least n_clusters distinct
            # points, so some point is still not a center.
            index = rng.choice(n_samples, p=d2 / d2.sum())
            centers[j] = X[index]
            d2 = np.minimum(d2, np.sum((X - centers[j]) ** 2, axis=1))
        return centers

    # -- Lloyd iterations ---------------------------------------------------

    @staticmethod
    def _update_centers(
        X: FloatArray,
        centers: FloatArray,
        labels: NDArray[np.int64],
        d2_min: FloatArray,
    ) -> FloatArray:
        """Move every center to the mean of its cluster; fix empty clusters."""
        n_clusters = centers.shape[0]
        counts = np.bincount(labels, minlength=n_clusters)
        # Per-feature bincount (a loop over features, not samples) is the
        # vectorized way to sum the points of each cluster.
        sums = np.column_stack(
            [
                np.bincount(labels, weights=X[:, f], minlength=n_clusters)
                for f in range(X.shape[1])
            ]
        )
        new_centers = centers.copy()
        nonempty = counts > 0
        new_centers[nonempty] = sums[nonempty] / counts[nonempty, None]

        # Relocate each empty cluster to the point farthest from its own
        # center. Points that are the only member of their cluster are
        # excluded so the move cannot empty another cluster; one always
        # exists because n_samples >= n_clusters.
        for j in np.flatnonzero(~nonempty):
            movable = np.where(counts[labels] > 1, d2_min, -1.0)
            i = int(np.argmax(movable))
            counts[labels[i]] -= 1
            counts[j] = 1
            labels[i] = j
            d2_min[i] = 0.0
            new_centers[j] = X[i]
        return new_centers

    def _lloyd(
        self, X: FloatArray, centers: FloatArray, tol: float
    ) -> tuple[FloatArray, NDArray[np.int64], float, int]:
        """Run Lloyd iterations from ``centers``; return the final state."""
        labels_old = np.full(X.shape[0], -1, dtype=np.int64)
        n_iter = 0
        for iteration in range(1, self.max_iter + 1):
            n_iter = iteration
            d2 = _squared_distances(X, centers)
            labels = d2.argmin(axis=1).astype(np.int64, copy=False)
            if np.array_equal(labels, labels_old):
                break  # same assignment twice: centers are exactly stable
            new_centers = self._update_centers(
                X, centers, labels.copy(), d2[np.arange(X.shape[0]), labels]
            )
            shift = float(np.sum((new_centers - centers) ** 2))
            centers = new_centers
            labels_old = labels
            if shift <= tol:
                break
        # The loop may stop right after an update, so assign once more: this
        # makes ``labels_`` exactly what ``predict`` returns on the training
        # data, and the inertia consistent with the returned centers.
        labels = _squared_distances(X, centers).argmin(axis=1).astype(np.int64)
        return centers, labels, _inertia(X, centers, labels), n_iter

    # -- public API ---------------------------------------------------------

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> Self:
        """Compute k-means clustering.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : None
            Ignored; present for API consistency.

        Returns
        -------
        self : KMeans
            The fitted estimator.

        Raises
        ------
        ValueError
            If a hyperparameter or the data is invalid, if ``n_clusters``
            exceeds ``n_samples``, if the explicit ``init`` has the wrong
            shape, or if ``init`` is a string and ``X`` has fewer distinct
            points than ``n_clusters``.
        """
        init_array = self._check_params()
        X_checked = check_array(X)
        n_samples, n_features = X_checked.shape
        n_clusters = int(self.n_clusters)
        if n_clusters > n_samples:
            raise ValueError(
                f"n_clusters={n_clusters} cannot exceed the number of "
                f"samples ({n_samples})."
            )
        if init_array is not None and init_array.shape[1] != n_features:
            raise ValueError(
                f"init has {init_array.shape[1]} features but X has {n_features}."
            )

        rng = check_random_state(self.random_state)
        distinct_idx = np.empty(0, dtype=np.intp)
        if init_array is None:
            _, distinct_idx = np.unique(X_checked, axis=0, return_index=True)
            if len(distinct_idx) < n_clusters:
                raise ValueError(
                    f"X has only {len(distinct_idx)} distinct points, fewer than "
                    f"n_clusters={n_clusters}. Reduce n_clusters or pass "
                    "explicit starting centers with init."
                )

        # Scale-free stopping threshold: see the ``tol`` parameter.
        tol = float(self.tol) * float(np.mean(np.var(X_checked, axis=0)))
        n_runs = 1 if init_array is not None else int(self.n_init)

        best: tuple[FloatArray, NDArray[np.int64], float, int] | None = None
        for _ in range(n_runs):
            if init_array is not None:
                start = init_array.copy()
            elif self.init == "random":
                chosen = rng.choice(distinct_idx, size=n_clusters, replace=False)
                start = X_checked[chosen]
            else:
                start = self._kmeans_plus_plus(X_checked, n_clusters, rng)
            result = self._lloyd(X_checked, start, tol)
            if best is None or result[2] < best[2]:
                best = result

        assert best is not None  # n_runs >= 1
        self.cluster_centers_, self.labels_, self.inertia_, self.n_iter_ = best
        self.n_features_in_ = n_features
        return self

    def _validated(self, X: ArrayLike) -> FloatArray:
        check_is_fitted(self)
        X_checked = check_array(X)
        check_n_features(X_checked, self.n_features_in_)
        return X_checked

    def predict(self, X: ArrayLike) -> NDArray[np.int64]:
        """Assign each sample to its nearest cluster center.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to assign.

        Returns
        -------
        labels : ndarray of shape (n_samples,)
            Index of the closest center of each sample.

        Raises
        ------
        NotFittedError
            If the model has not been fitted.
        ValueError
            If ``X`` is invalid or has a different number of features than
            the data seen during ``fit``.
        """
        X_checked = self._validated(X)
        d2 = _squared_distances(X_checked, self.cluster_centers_)
        return d2.argmin(axis=1).astype(np.int64, copy=False)

    def transform(self, X: ArrayLike) -> FloatArray:
        """Return the Euclidean distance from each sample to every center.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to transform.

        Returns
        -------
        distances : ndarray of shape (n_samples, n_clusters)
            Distance of each sample to each cluster center.

        Raises
        ------
        NotFittedError
            If the model has not been fitted.
        ValueError
            If ``X`` is invalid or has a different number of features than
            the data seen during ``fit``.
        """
        X_checked = self._validated(X)
        distances: FloatArray = np.sqrt(
            _squared_distances(X_checked, self.cluster_centers_)
        )
        return distances

    def fit_transform(self, X: ArrayLike, y: ArrayLike | None = None) -> FloatArray:
        """Fit to ``X`` and return the distances of ``X`` to every center.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : None
            Ignored; present for API consistency.

        Returns
        -------
        distances : ndarray of shape (n_samples, n_clusters)
            Distance of each sample to each cluster center.
        """
        return self.fit(X, y).transform(X)

    def score(self, X: ArrayLike, y: ArrayLike | None = None) -> float:
        """Return the negative inertia of ``X`` with respect to the centers.

        Negated so that, as for every estimator's ``score``, higher is better.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to score.
        y : None
            Ignored; present for API consistency.

        Returns
        -------
        score : float
            Minus the sum of squared distances of each sample to its nearest
            center.

        Raises
        ------
        NotFittedError
            If the model has not been fitted.
        ValueError
            If ``X`` is invalid or has a different number of features than
            the data seen during ``fit``.
        """
        X_checked = self._validated(X)
        labels = _squared_distances(X_checked, self.cluster_centers_).argmin(axis=1)
        return -_inertia(X_checked, self.cluster_centers_, labels.astype(np.int64))
