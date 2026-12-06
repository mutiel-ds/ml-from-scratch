"""Principal component analysis."""

from typing import Self

import numpy as np

from mlfs._typing import ArrayLike, FloatArray
from mlfs.base import BaseTransformer, check_is_fitted
from mlfs.utils.validation import check_array, check_n_features

__all__ = ["PCA"]


class PCA(BaseTransformer):
    r"""Principal component analysis via the singular value decomposition.

    Finds the orthogonal directions along which the data varies the most and
    projects the data onto the first ``n_components`` of them.

    Let :math:`X \in \mathbb{R}^{n \times p}` be the data and
    :math:`\bar{x}` its column means. PCA works on the centered data
    :math:`X_c = X - \bar{x}`. Its thin singular value decomposition is

    .. math::

        X_c = U \Sigma V^\top ,

    where the rows of :math:`V^\top` are the principal axes (``components_``)
    and :math:`\sigma_1 \ge \sigma_2 \ge \dots` are the singular values. The
    sample covariance matrix is

    .. math::

        C = \frac{X_c^\top X_c}{n - 1}
          = V \frac{\Sigma^2}{n - 1} V^\top ,

    so the columns of :math:`V` are its eigenvectors and the variance along
    the :math:`i`-th component is the eigenvalue

    .. math::

        \lambda_i = \frac{\sigma_i^2}{n - 1} .

    The explained variance ratio of component :math:`i` is
    :math:`\lambda_i / \sum_j \lambda_j`. The projection of the data is
    :math:`Z = X_c V_k = U_k \Sigma_k`, keeping the first :math:`k` columns.
    With ``whiten=True`` every component is divided by its standard deviation,

    .. math::

        Z_{\text{white}} = X_c V_k \Lambda_k^{-1/2} ,

    so the output has unit variance and identity covariance. The projection is
    undone (approximately, if :math:`k` is smaller than the rank) by

    .. math::

        \hat{X} = Z V_k^	op + ar{x} ,

    which, among all rank-:math:`k` linear reconstructions, minimizes the
    squared error (Eckart-Young theorem).

    The SVD of :math:`X_c` is computed directly instead of eigendecomposing
    :math:`X_c^\top X_c`: forming the covariance matrix squares the condition
    number, which loses about half of the significant digits for the small
    components.

    Parameters
    ----------
    n_components : int, float or None, default=None
        Number of components to keep. ``None`` keeps
        ``min(n_samples, n_features)`` components. An int must satisfy
        ``1 <= n_components <= min(n_samples, n_features)``. A float in
        ``(0, 1)`` selects the smallest number of components whose cumulative
        explained variance ratio is strictly greater than that fraction (the
        scikit-learn convention).
    whiten : bool, default=False
        If True, the transformed components are scaled to unit variance.
        This removes the relative scale between components, which can help
        downstream estimators that assume isotropic data.

    Attributes
    ----------
    components_ : ndarray of shape (n_components_, n_features)
        Principal axes, sorted by decreasing explained variance. Each row has
        unit norm. The sign of each row is fixed so that its entry of largest
        absolute value is positive (the first one if there is a tie), which is
        what scikit-learn does, making the results directly comparable.
    explained_variance_ : ndarray of shape (n_components_,)
        Variance along each component, :math:`\sigma_i^2 / (n - 1)`.
    explained_variance_ratio_ : ndarray of shape (n_components_,)
        Fraction of the total variance explained by each component. All zeros
        if the data has no variance.
    singular_values_ : ndarray of shape (n_components_,)
        Singular values of the centered data for the kept components.
    mean_ : ndarray of shape (n_features,)
        Per-feature mean of the training data.
    n_components_ : int
        Number of components kept.
    noise_variance_ : float
        Mean of the explained variances of the discarded components; 0.0 if
        none is discarded.
    n_samples_ : int
        Number of samples seen during ``fit``.
    n_features_in_ : int
        Number of features seen during ``fit``.

    Examples
    --------
    Points on the line ``y = 2x`` have all their variance along one direction:

    >>> from mlfs.decomposition import PCA
    >>> pca = PCA(n_components=1).fit([[1, 2], [2, 4], [3, 6]])
    >>> pca.components_.round(4)
    array([[0.4472, 0.8944]])
    >>> pca.explained_variance_.round(4)
    array([5.])
    >>> pca.explained_variance_ratio_.round(4)
    array([1.])
    >>> Z = pca.transform([[4, 8]])
    >>> Z.round(4)
    array([[4.4721]])
    >>> pca.inverse_transform(Z).round(4)
    array([[4., 8.]])
    """

    components_: FloatArray
    explained_variance_: FloatArray
    explained_variance_ratio_: FloatArray
    singular_values_: FloatArray
    mean_: FloatArray
    n_components_: int
    noise_variance_: float
    n_samples_: int
    n_features_in_: int

    def __init__(
        self,
        n_components: int | float | None = None,
        whiten: bool = False,
    ) -> None:
        self.n_components = n_components
        self.whiten = whiten

    def _check_params(self) -> None:
        """Raise ``ValueError`` if a hyperparameter has an invalid type or value."""
        if not isinstance(self.whiten, bool | np.bool_):
            raise ValueError(f"whiten must be a bool, got {self.whiten!r}.")
        n = self.n_components
        if n is None:
            return
        # bool is a subclass of int, so True would otherwise mean "1 component".
        if isinstance(n, bool | np.bool_):
            raise ValueError(f"n_components must not be a bool, got {n!r}.")
        if isinstance(n, int | np.integer):
            if n < 1:
                raise ValueError(f"n_components must be >= 1 when an int, got {n}.")
        elif isinstance(n, float | np.floating):
            # Checking isfinite first also rejects NaN, which would slip
            # through a plain range comparison.
            if not np.isfinite(n) or not 0 < n < 1:
                raise ValueError(
                    f"n_components must be in the open interval (0, 1) when a "
                    f"float, got {n}."
                )
        else:
            raise ValueError(
                f"n_components must be None, an int or a float, got {n!r}."
            )

    def _scale(self) -> FloatArray:
        """Return the per-component standard deviations used for whitening."""
        scale: FloatArray = np.sqrt(self.explained_variance_)
        # A component with (numerically) zero variance cannot be scaled to unit
        # variance; leave it untouched instead of dividing by zero.
        scale[scale < np.finfo(np.float64).eps] = 1.0
        return scale

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> Self:
        """Fit PCA to ``X``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : None
            Ignored; present for API consistency.

        Returns
        -------
        self : PCA
            The fitted estimator.

        Raises
        ------
        ValueError
            If a hyperparameter or the data is invalid, if there is a single
            sample, or if an integer ``n_components`` exceeds
            ``min(n_samples, n_features)``.
        """
        self._check_params()
        X_checked = check_array(X)
        n_samples, n_features = X_checked.shape
        if n_samples < 2:
            raise ValueError(
                f"PCA needs at least 2 samples to estimate variances, got {n_samples}."
            )
        max_components = min(n_samples, n_features)

        n = self.n_components
        if isinstance(n, int | np.integer) and n > max_components:
            raise ValueError(
                f"n_components={n} must be <= min(n_samples, n_features)="
                f"{max_components}."
            )

        mean = X_checked.mean(axis=0)
        # Subtracting creates a new array, so the caller's data is untouched.
        X_centered = X_checked - mean
        _, S, Vt = np.linalg.svd(X_centered, full_matrices=False)

        # Each SVD axis is only defined up to sign. Make the entry of largest
        # absolute value in every row positive, like scikit-learn does.
        pivot = np.argmax(np.abs(Vt), axis=1)
        signs = np.sign(Vt[np.arange(Vt.shape[0]), pivot])
        Vt = Vt * signs[:, np.newaxis]

        explained_variance = S**2 / (n_samples - 1)
        total_variance = explained_variance.sum()
        if total_variance > 0:
            ratio = explained_variance / total_variance
        else:  # constant data: nothing to explain, avoid 0 / 0
            ratio = np.zeros_like(explained_variance)

        if n is None:
            n_keep = max_components
        elif isinstance(n, float | np.floating):
            # side="right" makes the kept variance strictly exceed the
            # threshold. min() guards against the cumulative sum rounding to
            # slightly less than 1.
            n_keep = min(
                int(np.searchsorted(np.cumsum(ratio), n, side="right")) + 1,
                max_components,
            )
        else:
            n_keep = int(n)

        if n_keep < max_components:
            self.noise_variance_ = float(explained_variance[n_keep:].mean())
        else:
            self.noise_variance_ = 0.0
        self.components_ = Vt[:n_keep]
        self.explained_variance_ = explained_variance[:n_keep]
        self.explained_variance_ratio_ = ratio[:n_keep]
        self.singular_values_ = S[:n_keep]
        self.mean_ = mean
        self.n_components_ = n_keep
        self.n_samples_ = n_samples
        self.n_features_in_ = n_features
        return self

    def transform(self, X: ArrayLike) -> FloatArray:
        """Project ``X`` onto the principal components.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Data to project.

        Returns
        -------
        X_new : ndarray of shape (n_samples, n_components_)
            Projected data, scaled to unit variance if ``whiten=True``.

        Raises
        ------
        NotFittedError
            If the estimator has not been fitted.
        ValueError
            If ``X`` is invalid or has a different number of features than
            the data seen during ``fit``.
        """
        check_is_fitted(self)
        X_checked = check_array(X)
        check_n_features(X_checked, self.n_features_in_)
        X_new: FloatArray = (X_checked - self.mean_) @ self.components_.T
        if self.whiten:
            X_new = X_new / self._scale()
        return X_new

    def inverse_transform(self, X: ArrayLike) -> FloatArray:
        r"""Map projected data back to the original feature space.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_components_)
            Projected data, as returned by ``transform``.

        Returns
        -------
        X_original : ndarray of shape (n_samples, n_features)
            Reconstruction :math:`Z V_k^\\top + \\bar{x}`. Whitening is undone
            first. It is exact only if no component was discarded.

        Raises
        ------
        NotFittedError
            If the estimator has not been fitted.
        ValueError
            If ``X`` is invalid or does not have ``n_components_`` columns.
        """
        check_is_fitted(self)
        X_checked = check_array(X)
        if X_checked.shape[1] != self.n_components_:
            raise ValueError(
                f"X has {X_checked.shape[1]} columns, but the estimator keeps "
                f"{self.n_components_} components."
            )
        if self.whiten:
            X_checked = X_checked * self._scale()
        result: FloatArray = X_checked @ self.components_ + self.mean_
        return result
