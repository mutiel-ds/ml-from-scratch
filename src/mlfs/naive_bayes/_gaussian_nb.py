"""Gaussian naive Bayes classifier."""

from typing import Any, Self

import numpy as np

from mlfs._typing import ArrayLike, FloatArray, NDArray
from mlfs.base import BaseClassifier, check_is_fitted
from mlfs.utils.validation import check_array, check_n_features, check_X_y

__all__ = ["GaussianNB"]


def _logsumexp(A: FloatArray) -> FloatArray:
    r"""Compute :math:`\log \sum_j e^{a_{ij}}` for every row of ``A``.

    Adding a constant to a whole row shifts the result by the same constant,
    so the row maximum is subtracted first: the largest exponential is then
    :math:`e^0 = 1`, which can neither overflow nor leave a zero argument for
    the logarithm, even when every entry is around ``-1000``.

    Parameters
    ----------
    A : ndarray of shape (n_samples, n_classes)
        Log-scale values; entries may be ``-inf`` as long as each row has at
        least one finite entry. Not modified.

    Returns
    -------
    out : ndarray of shape (n_samples,)
        The log of the sum of the exponentials of each row.
    """
    row_max = A.max(axis=1, keepdims=True)
    # keepdims gives shape (n_samples, 1), which broadcasts across the columns.
    total: FloatArray = row_max[:, 0] + np.log(np.exp(A - row_max).sum(axis=1))
    return total


def _encode_labels(y: NDArray[Any]) -> tuple[NDArray[Any], NDArray[np.intp]]:
    """Map arbitrary class labels to the integers ``0, ..., n_classes - 1``.

    Parameters
    ----------
    y : ndarray of shape (n_samples,)
        Labels of any sortable dtype, for example integers or strings.

    Returns
    -------
    classes : ndarray of shape (n_classes,)
        The sorted unique labels.
    indices : ndarray of shape (n_samples,)
        The position of each label in ``classes``, so that
        ``classes[indices]`` equals ``y``.

    Raises
    ------
    ValueError
        If ``y`` has NaN or infinite values.
    """
    # np.unique would silently treat NaN as one more class label.
    if y.dtype.kind == "f" and not np.all(np.isfinite(y)):
        raise ValueError("y contains NaN or infinite values.")
    classes, indices = np.unique(y, return_inverse=True)
    return classes, indices


class GaussianNB(BaseClassifier):
    r"""Gaussian naive Bayes.

    A generative classifier: instead of modelling :math:`P(y \mid x)` directly,
    it models how the features are distributed within each class and inverts
    the model with Bayes' rule:

    .. math::

        P(y = k \mid x) = \frac{P(y = k)\, p(x \mid y = k)}
        {\sum_{j} P(y = j)\, p(x \mid y = j)} .

    The *naive* assumption is that the :math:`d` features are independent
    given the class, so the joint density factorizes, and each factor is a
    one-dimensional Gaussian with its own mean :math:`\mu_{kj}` and variance
    :math:`\sigma_{kj}^2`:

    .. math::

        p(x \mid y = k) = \prod_{j=1}^{d}
        \frac{1}{\sqrt{2\pi\sigma_{kj}^2}}
        \exp\!\left( -\frac{(x_j - \mu_{kj})^2}{2\sigma_{kj}^2} \right).

    Fitting needs no optimization. The maximum-likelihood estimates are the
    per-class sample means and (biased, divide-by-:math:`n_k`) variances, and
    the class prior is the class frequency :math:`n_k / n` unless ``priors``
    is given.

    **Log space.** A product of many small densities underflows to zero, so
    everything is computed with logarithms. The joint log-likelihood of class
    :math:`k` is

    .. math::

        \log P(y = k) + \log p(x \mid y = k) = \log P(y = k)
        - \frac{1}{2} \sum_{j=1}^{d} \left[
        \log\left(2\pi\sigma_{kj}^2\right)
        + \frac{(x_j - \mu_{kj})^2}{\sigma_{kj}^2} \right].

    Since the logarithm is increasing, the predicted class is the argmax of
    this quantity. The posterior needs the denominator of Bayes' rule, a
    log-sum-exp, which subtracts the largest term before exponentiating:

    .. math::

        \log \sum_j e^{a_j} = m + \log \sum_j e^{a_j - m},
        \qquad m = \max_j a_j ,

    so that probabilities stay accurate for points so far from every class
    that :math:`e^{a_j}` alone would be ``0.0``.

    **Smoothing.** A feature that is constant within a class has variance 0
    and would make the density degenerate. As in scikit-learn, a fraction
    ``var_smoothing`` of the largest variance among the features of the
    whole training set is added to every variance.

    Parameters
    ----------
    priors : array-like of shape (n_classes,), default=None
        Prior probabilities of the classes, in the order of ``classes_``
        (the sorted labels). They must be finite, non-negative and sum to 1.
        If None, the class frequencies in the training data are used.
    var_smoothing : float, default=1e-9
        Finite and ``>= 0``. Portion of the largest feature variance added to
        all variances for numerical stability.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        The sorted class labels.
    class_count_ : ndarray of shape (n_classes,)
        Number of training samples in each class.
    class_prior_ : ndarray of shape (n_classes,)
        Prior probability of each class.
    theta_ : ndarray of shape (n_classes, n_features)
        Mean of each feature per class.
    var_ : ndarray of shape (n_classes, n_features)
        Variance of each feature per class, including ``epsilon_``.
    epsilon_ : float
        The absolute amount added to every variance.
    n_features_in_ : int
        Number of features seen during ``fit``.

    Examples
    --------
    >>> from mlfs.naive_bayes import GaussianNB
    >>> X = [[-1.0], [1.0], [3.0], [5.0]]
    >>> model = GaussianNB().fit(X, ["a", "a", "b", "b"])
    >>> model.theta_
    array([[0.],
           [4.]])
    >>> model.var_.round(3)
    array([[1.],
           [1.]])
    >>> model.predict([[0.5], [3.5]])
    array(['a', 'b'], dtype='<U1')
    >>> model.predict_proba([[2.0]]).round(3)
    array([[0.5, 0.5]])

    A point far from both classes keeps well-defined probabilities:

    >>> model.predict_proba([[1000.0]])
    array([[0., 1.]])
    """

    classes_: NDArray[Any]
    class_count_: FloatArray
    class_prior_: FloatArray
    theta_: FloatArray
    var_: FloatArray
    epsilon_: float
    n_features_in_: int

    def __init__(
        self,
        priors: ArrayLike | None = None,
        var_smoothing: float = 1e-9,
    ) -> None:
        self.priors = priors
        self.var_smoothing = var_smoothing

    def _check_params(self) -> None:
        """Raise ``ValueError`` if ``var_smoothing`` is invalid."""
        # Checking isfinite first also rejects NaN, which would slip through a
        # plain ``< 0`` comparison.
        if not np.isfinite(self.var_smoothing) or self.var_smoothing < 0:
            raise ValueError(
                f"var_smoothing must be finite and >= 0, got {self.var_smoothing}."
            )

    def _check_priors(self, priors: ArrayLike, n_classes: int) -> FloatArray:
        """Return the validated ``priors`` as a float array.

        Raises
        ------
        ValueError
            If ``priors`` is not a vector of ``n_classes`` finite,
            non-negative numbers summing to 1.
        """
        try:
            priors = np.array(priors, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"priors could not be converted to floats: {exc}") from exc
        if priors.ndim != 1 or priors.shape[0] != n_classes:
            raise ValueError(
                f"priors must have shape ({n_classes},), one probability per "
                f"class, but got shape {priors.shape}."
            )
        if not np.all(np.isfinite(priors)) or np.any(priors < 0):
            raise ValueError("priors must be finite and non-negative.")
        if not np.isclose(priors.sum(), 1.0):
            raise ValueError(f"priors must sum to 1, but they sum to {priors.sum()}.")
        return priors

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Fit Gaussian naive Bayes to the training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : array-like of shape (n_samples,)
            Labels, of any sortable type, for example integers or strings.
            A single class is allowed.

        Returns
        -------
        self : GaussianNB
            The fitted estimator.

        Raises
        ------
        ValueError
            If a hyperparameter or the data is invalid, or if some variance
            is zero because ``var_smoothing`` is too small to prevent it.
        """
        self._check_params()
        X_checked, y_checked = check_X_y(X, y, y_numeric=False)
        classes, indices = _encode_labels(y_checked)
        n_classes = len(classes)
        n_samples, n_features = X_checked.shape

        priors = (
            None if self.priors is None else self._check_priors(self.priors, n_classes)
        )

        # Per-class statistics from the rows of each class. A loop over classes
        # (not samples) keeps the code simple and exact.
        counts = np.bincount(indices, minlength=n_classes).astype(np.float64)
        theta = np.empty((n_classes, n_features))
        var = np.empty((n_classes, n_features))
        for k in range(n_classes):
            X_k = X_checked[indices == k]
            theta[k] = X_k.mean(axis=0)
            var[k] = X_k.var(axis=0)

        # Scaled by the variance of the whole data set, so the smoothing is
        # relative to the units of the features.
        epsilon = self.var_smoothing * float(np.max(X_checked.var(axis=0)))
        var += epsilon
        if np.any(var <= 0):
            raise ValueError(
                "Some feature has zero variance within a class and "
                "var_smoothing is too small to fix it; use a positive "
                "var_smoothing, for example 1e-9."
            )

        self.classes_ = classes
        self.class_count_ = counts
        self.class_prior_ = counts / n_samples if priors is None else priors
        self.theta_ = theta
        self.var_ = var
        self.epsilon_ = epsilon
        self.n_features_in_ = n_features
        return self

    def _joint_log_likelihood(self, X: ArrayLike) -> FloatArray:
        r"""Return :math:`\log P(y = k) + \log p(x \mid y = k)` for each class.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to score.

        Returns
        -------
        jll : ndarray of shape (n_samples, n_classes)
            Column ``k`` belongs to ``classes_[k]``.
        """
        check_is_fitted(self)
        X_checked = check_array(X)
        check_n_features(X_checked, self.n_features_in_)

        # A prior of exactly 0 is allowed and means the class is impossible:
        # its log is -inf, which the argmax and log-sum-exp both handle.
        with np.errstate(divide="ignore"):
            log_prior = np.log(self.class_prior_)
        # Broadcasting (n_samples, 1, n_features) against (n_classes, n_features)
        # gives (n_samples, n_classes, n_features), summed over the features.
        diff = X_checked[:, None, :] - self.theta_
        log_density = -0.5 * (np.log(2 * np.pi * self.var_) + diff**2 / self.var_).sum(
            axis=2
        )
        jll: FloatArray = log_prior + log_density
        return jll

    def predict_log_proba(self, X: ArrayLike) -> FloatArray:
        """Return the log of the posterior probability of each class.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to predict.

        Returns
        -------
        log_proba : ndarray of shape (n_samples, n_classes)
            Column ``k`` is the log-probability of ``classes_[k]``. Unlike
            the log of ``predict_proba``, it stays finite for points where
            a probability would be rounded to 0.

        Raises
        ------
        NotFittedError
            If the model has not been fitted.
        ValueError
            If ``X`` is invalid or has a different number of features than
            the data seen during ``fit``.
        """
        jll = self._joint_log_likelihood(X)
        log_proba: FloatArray = jll - _logsumexp(jll)[:, None]
        return log_proba

    def predict_proba(self, X: ArrayLike) -> FloatArray:
        """Return the posterior probability of each class for ``X``.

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
        proba: FloatArray = np.exp(self.predict_log_proba(X))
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
            The labels, taken from ``classes_``. When several classes tie for
            the highest joint log-likelihood, the first of them in
            ``classes_`` wins.

        Raises
        ------
        NotFittedError
            If the model has not been fitted.
        ValueError
            If ``X`` is invalid or has a different number of features than
            the data seen during ``fit``.
        """
        # The normalizing constant is the same for every class, so the argmax
        # of the joint log-likelihood is the argmax of the posterior.
        best = self._joint_log_likelihood(X).argmax(axis=1)
        labels: NDArray[Any] = self.classes_[best]
        return labels
