"""One-vs-rest (one-vs-all) meta-classifier."""

from collections.abc import Callable
from typing import Any, Self

import numpy as np

from mlfs._typing import ArrayLike, FloatArray, NDArray
from mlfs.base import BaseClassifier, check_is_fitted, clone
from mlfs.linear_model import LogisticRegression
from mlfs.utils.validation import (
    check_array,
    check_n_features,
    check_X_y,
    encode_labels,
)

__all__ = ["OneVsRestClassifier"]


def _binary_scores(estimator: Any, X: FloatArray) -> FloatArray:
    """Score the positive class with one fitted binary estimator.

    The decision function is preferred, as in scikit-learn: it is defined for
    models that have no probabilities, and it does not saturate at 0 and 1.
    """
    if hasattr(estimator, "decision_function"):
        scores: FloatArray = np.asarray(estimator.decision_function(X), dtype=float)
    else:
        scores = np.asarray(estimator.predict_proba(X), dtype=float)[:, 1]
    return scores


class OneVsRestClassifier(BaseClassifier):
    r"""One-vs-rest (one-vs-all) strategy for multiclass classification.

    A binary classifier is fitted for each of the :math:`K` classes, on the
    question "does the sample belong to class :math:`k` or to any other
    class?". With the binary target :math:`t_{ik} = 1` if :math:`y_i = k` and
    0 otherwise, estimator :math:`k` learns a score :math:`s_k(x)` from
    :math:`\{(x_i, t_{ik})\}`, and the prediction is the class whose
    estimator is most confident:

    .. math::

        \hat{y}(x) = \operatorname*{arg\,max}_{k \in \{1, \dots, K\}} s_k(x).

    The score :math:`s_k` is the ``decision_function`` of the binary estimator
    when it has one, otherwise its probability of the positive class.

    With exactly two classes the strategy collapses to one estimator fitted on
    the original problem, as in scikit-learn.

    **Probabilities.** When the base estimator has ``predict_proba``, the
    positive probabilities :math:`p_k(x)` of the :math:`K` estimators are
    rescaled so that each row sums to one:

    .. math::

        P(y = k \mid x) \approx \frac{p_k(x)}{\sum_{j=1}^{K} p_j(x)}.

    This is a heuristic: the :math:`K` models never see each other, so their
    outputs do not form a joint distribution. If every :math:`p_j(x)` is zero
    (possible for trees or nearest neighbors) the row is uniform, whereas
    scikit-learn returns a row of zeros there.

    **Trade-offs against softmax regression.** Softmax regression
    (:class:`~mlfs.linear_model.LogisticRegression` with three or more
    classes) fits all classes jointly with one loss, so its probabilities are
    coherent by construction. One-vs-rest instead

    * trains :math:`K` independent models (easy to parallelize, and it works
      with any binary classifier, including ones that cannot be generalized
      to several classes);
    * produces scores that are not calibrated against each other, since each
      model was fitted on a different problem and has its own scale;
    * faces imbalanced binary problems: each positive class is outnumbered by
      the other :math:`K - 1` classes together, roughly :math:`1/K` of the
      samples for balanced data.

    Parameters
    ----------
    estimator : BaseClassifier or None, default=None
        The binary classifier to wrap. It must have a ``decision_function`` or
        a ``predict_proba`` method. It is never fitted: each class gets a
        fresh copy made with :func:`~mlfs.base.clone`. ``None`` means
        :class:`~mlfs.linear_model.LogisticRegression` with default
        parameters. This default is a deliberate difference from
        scikit-learn, where ``estimator`` is required, because every
        hyperparameter here must have a default.

    Attributes
    ----------
    estimators_ : list of BaseClassifier
        The fitted binary estimators, one per class in the order of
        ``classes_``; a single one if there are two classes.
    classes_ : ndarray of shape (n_classes,)
        The sorted class labels.
    n_classes_ : int
        Number of classes.
    n_features_in_ : int
        Number of features seen during ``fit``.

    Notes
    -----
    ``predict_proba`` and ``decision_function`` exist only when the base
    estimator has them, as in scikit-learn: ``hasattr(model, "predict_proba")``
    is a reliable test, and accessing the missing method raises
    ``AttributeError``.

    Examples
    --------
    >>> from mlfs.linear_model import LogisticRegression
    >>> from mlfs.multiclass import OneVsRestClassifier
    >>> X = [[-3.0], [0.0], [3.0]]
    >>> model = OneVsRestClassifier(LogisticRegression(max_iter=20_000))
    >>> model = model.fit(X, ["low", "mid", "top"])
    >>> len(model.estimators_)
    3
    >>> model.predict(X)
    array(['low', 'mid', 'top'], dtype='<U3')
    >>> model.decision_function([[0.0]]).round(2)
    array([[-1.27, -0.69, -1.27]])
    >>> model.predict_proba([[0.0]]).round(3)
    array([[0.284, 0.433, 0.284]])

    A different base estimator, here a Gaussian naive Bayes model:

    >>> from mlfs.naive_bayes import GaussianNB
    >>> X = [[-3.0], [-2.0], [0.0], [1.0], [3.0], [4.0]]
    >>> model = OneVsRestClassifier(GaussianNB()).fit(X, [1, 1, 2, 2, 3, 3])
    >>> model.predict([[-2.5], [0.5], [3.5]])
    array([1, 2, 3])
    """

    estimators_: list[BaseClassifier]
    classes_: NDArray[Any]
    n_classes_: int
    n_features_in_: int

    def __init__(self, estimator: BaseClassifier | None = None) -> None:
        self.estimator = estimator

    def _base_estimator(self) -> BaseClassifier:
        """Return the given estimator, or the default one if it is ``None``."""
        # Resolved here and not in __init__, which must store its argument as is.
        if self.estimator is None:
            return LogisticRegression()
        return self.estimator

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Fit one binary estimator per class.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : array-like of shape (n_samples,)
            Labels of any sortable type, for example integers or strings. At
            least two distinct values are required.

        Returns
        -------
        self : OneVsRestClassifier
            The fitted estimator.

        Raises
        ------
        ValueError
            If ``estimator`` is not a classifier with a ``decision_function``
            or ``predict_proba`` method, if the data is invalid, or if ``y``
            contains fewer than two classes.
        """
        base = self._base_estimator()
        if not isinstance(base, BaseClassifier):
            raise ValueError(
                f"estimator must be a classifier (a BaseClassifier), got "
                f"{type(base).__name__}."
            )
        if not (hasattr(base, "decision_function") or hasattr(base, "predict_proba")):
            raise ValueError(
                f"{type(base).__name__} has neither decision_function nor "
                "predict_proba, so its confidence in a class cannot be compared "
                "with the other classes. Use another base estimator."
            )

        X_checked, y_checked = check_X_y(X, y, y_numeric=False)
        classes, indices = encode_labels(y_checked)
        if len(classes) < 2:
            raise ValueError(
                f"OneVsRestClassifier needs at least 2 distinct labels in y, got "
                f"{len(classes)}: {classes.tolist()}."
            )

        # Two classes need a single estimator: the second problem would be the
        # mirror image of the first.
        if len(classes) == 2:
            targets = [indices]
        else:
            targets = [(indices == k).astype(np.intp) for k in range(len(classes))]
        # Fresh copies, so the caller's estimator stays unfitted and no state
        # is shared between classes.
        self.estimators_ = [clone(base).fit(X_checked, t) for t in targets]
        self.classes_ = classes
        self.n_classes_ = len(classes)
        self.n_features_in_ = X_checked.shape[1]
        return self

    def _check_X(self, X: ArrayLike) -> FloatArray:
        check_is_fitted(self)
        X_checked = check_array(X)
        check_n_features(X_checked, self.n_features_in_)
        return X_checked

    def _scores(self, X: FloatArray) -> FloatArray:
        """Stack the binary scores: ``(n_samples, n_classes)``, or 1D if binary."""
        columns = [_binary_scores(est, X) for est in self.estimators_]
        if len(columns) == 1:
            return columns[0]
        return np.column_stack(columns)

    def _decision_function(self, X: ArrayLike) -> FloatArray:
        return self._scores(self._check_X(X))

    def _predict_proba(self, X: ArrayLike) -> FloatArray:
        X_checked = self._check_X(X)
        if len(self.estimators_) == 1:
            proba: FloatArray = np.asarray(self.estimators_[0].predict_proba(X_checked))  # type: ignore[attr-defined]
            return proba
        positive = np.column_stack(
            [np.asarray(est.predict_proba(X_checked))[:, 1] for est in self.estimators_]  # type: ignore[attr-defined]
        )
        totals = positive.sum(axis=1, keepdims=True)
        # No estimator claims the sample: with nothing to compare, stay neutral.
        uniform = np.full_like(positive, 1.0 / positive.shape[1])
        normalized: FloatArray = np.where(
            totals > 0, positive / np.where(totals > 0, totals, 1.0), uniform
        )
        return normalized

    @property
    def decision_function(self) -> Callable[[ArrayLike], FloatArray]:
        """Scores of each class, available if the base estimator has them.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to score.

        Returns
        -------
        scores : ndarray of shape (n_samples, n_classes) or (n_samples,)
            Column ``k`` holds the ``decision_function`` of the estimator of
            ``classes_[k]``, or its probability of the positive class if the
            base estimator only has ``predict_proba``. With two classes, the
            scores of the single estimator, shape ``(n_samples,)``: positive
            values favour ``classes_[1]`` for a decision function.

        Raises
        ------
        AttributeError
            When accessed and the base estimator has no ``decision_function``
            nor ``predict_proba``. (``fit`` rejects such estimators, so this
            only concerns unfitted models.)
        NotFittedError
            If the model has not been fitted.
        ValueError
            If ``X`` is invalid or has a different number of features than
            the data seen during ``fit``.
        """
        base = self._base_estimator()
        if not (hasattr(base, "decision_function") or hasattr(base, "predict_proba")):
            raise AttributeError(
                f"{type(base).__name__} has neither decision_function nor "
                "predict_proba."
            )
        return self._decision_function

    @property
    def predict_proba(self) -> Callable[[ArrayLike], FloatArray]:
        """Estimate class probabilities, available if the base estimator can.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to predict.

        Returns
        -------
        proba : ndarray of shape (n_samples, n_classes)
            With three or more classes, column ``k`` is the positive
            probability of the estimator of ``classes_[k]`` and every row is
            normalized to sum to 1 (uniform if all the positive probabilities
            are 0). With two classes, the probabilities of the single
            estimator.

        Raises
        ------
        AttributeError
            When accessed and the base estimator has no ``predict_proba``.
        NotFittedError
            If the model has not been fitted.
        ValueError
            If ``X`` is invalid or has a different number of features than
            the data seen during ``fit``.
        """
        base = self._base_estimator()
        if not hasattr(base, "predict_proba"):
            raise AttributeError(
                f"{type(base).__name__} has no predict_proba, so "
                "OneVsRestClassifier cannot give probabilities."
            )
        return self._predict_proba

    def predict(self, X: ArrayLike) -> NDArray[Any]:
        """Predict the class whose binary estimator gives the highest score.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to predict.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            The predicted labels, taken from ``classes_``. When several
            classes tie for the highest score, the first of them in
            ``classes_`` wins. With two classes, the prediction of the single
            estimator.

        Raises
        ------
        NotFittedError
            If the model has not been fitted.
        ValueError
            If ``X`` is invalid or has a different number of features than
            the data seen during ``fit``.
        """
        X_checked = self._check_X(X)
        if len(self.estimators_) == 1:
            # The estimator's own rule (threshold, argmax, ...) for its two classes.
            best = np.asarray(self.estimators_[0].predict(X_checked), dtype=np.intp)
        else:
            best = self._scores(X_checked).argmax(axis=1)
        labels: NDArray[Any] = self.classes_[best]
        return labels
