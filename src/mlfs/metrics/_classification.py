"""Classification metrics."""

import numpy as np

from mlfs._typing import ArrayLike
from mlfs.utils.validation import check_array, encode_labels

__all__ = ["accuracy_score", "log_loss"]

# Rows of y_proba may be off from 1 by rounding, but not by more; the same
# tolerance as scikit-learn.
_SUM_ATOL = float(np.sqrt(np.finfo(np.float64).eps))


def accuracy_score(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    r"""Fraction of predictions that exactly match the true labels.

    .. math:: \mathrm{accuracy} = \frac{1}{n} \sum_{i=1}^{n} \mathbb{1}[y_i = \hat{y}_i]

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Ground-truth labels. Any comparable dtype (ints, strings, ...).
    y_pred : array-like of shape (n_samples,)
        Predicted labels.

    Returns
    -------
    accuracy : float
        Value in ``[0, 1]``.
    """
    true = np.asarray(y_true)
    pred = np.asarray(y_pred)
    if true.ndim != 1 or true.shape != pred.shape:
        raise ValueError(
            f"y_true and y_pred must be 1D with the same shape, got "
            f"{true.shape} and {pred.shape}."
        )
    if true.shape[0] == 0:
        raise ValueError("y_true contains 0 samples; at least 1 is required.")
    return float(np.mean(true == pred))


def log_loss(
    y_true: ArrayLike, y_proba: ArrayLike, *, labels: ArrayLike | None = None
) -> float:
    r"""Log loss (cross-entropy) of predicted class probabilities.

    The loss that logistic regression minimizes: the mean negative
    log-likelihood of the true labels under the predicted probabilities,

    .. math::

        L = -\frac{1}{n} \sum_{i=1}^{n} \log \hat{p}_{i, y_i},

    where :math:`\hat{p}_{i, k}` is the predicted probability that sample
    :math:`i` belongs to class :math:`k`. It is 0 for confident, correct
    predictions and grows without bound as the probability given to the true
    class goes to 0, so it rewards calibrated probabilities, not only correct
    labels. Probabilities are clipped to :math:`[\varepsilon, 1 - \varepsilon]`
    with :math:`\varepsilon` the float64 machine epsilon, so that a probability
    of exactly 0 gives a large finite loss instead of infinity.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True labels, of any sortable dtype.
    y_proba : array-like of shape (n_samples, n_classes) or (n_samples,)
        Predicted probabilities, as returned by ``predict_proba``. Column
        ``k`` belongs to the ``k``-th label in sorted order. For two classes a
        1-D array is also accepted, holding the probability of the second
        (larger) label.
    labels : array-like of shape (n_classes,), default=None
        All class labels. Needed when ``y_true`` does not contain every class
        that ``y_proba`` has a column for. If None, the sorted unique values
        of ``y_true`` are used.

    Returns
    -------
    loss : float
        Non-negative; lower is better. Always predicting equal probabilities
        for :math:`K` classes gives :math:`\log K`.

    Raises
    ------
    ValueError
        If the inputs have inconsistent shapes, if ``y_proba`` has values
        outside ``[0, 1]`` or rows that do not sum to 1, if there are fewer
        than two classes, or if ``y_true`` has a label missing from
        ``labels``.

    Examples
    --------
    >>> from mlfs.metrics import log_loss
    >>> round(log_loss([0, 1], [[0.5, 0.5], [0.5, 0.5]]), 4)  # log(2)
    0.6931
    >>> round(log_loss(["cat", "dog"], [0.2, 0.9]), 4)  # -(log 0.8 + log 0.9) / 2
    0.1643
    """
    true = np.asarray(y_true)
    if true.ndim != 1:
        raise ValueError(f"y_true must be 1D, got shape {true.shape}.")
    if true.shape[0] == 0:
        raise ValueError("y_true contains 0 samples; at least 1 is required.")
    if labels is None:
        classes, indices = encode_labels(true)
    else:
        classes = encode_labels(labels)[0]
        unknown = np.setdiff1d(true, classes)
        if unknown.size:
            raise ValueError(
                f"y_true contains labels not in labels: {unknown.tolist()}."
            )
        indices = np.searchsorted(classes, true)
    n_classes = len(classes)
    if n_classes < 2:
        raise ValueError(
            f"log_loss needs at least 2 classes, got {classes.tolist()}. Pass "
            "every class with the labels argument."
        )

    proba = np.asarray(y_proba)
    if proba.ndim == 1:
        if n_classes != 2:
            raise ValueError(
                f"A 1D y_proba is only allowed for 2 classes, got {n_classes}."
            )
        positive = check_array(proba, ensure_2d=False)
        proba = np.column_stack([1.0 - positive, positive])
    else:
        proba = check_array(proba)
    if proba.shape != (true.shape[0], n_classes):
        raise ValueError(
            f"y_proba must have shape ({true.shape[0]}, {n_classes}), one row per "
            f"sample and one column per class, got {np.shape(y_proba)}."
        )
    if np.any(proba < 0) or np.any(proba > 1):
        raise ValueError("y_proba values must lie in [0, 1].")
    if not np.allclose(proba.sum(axis=1), 1.0, rtol=0.0, atol=_SUM_ATOL):
        raise ValueError("The rows of y_proba must sum to 1.")

    eps = np.finfo(np.float64).eps
    chosen = np.clip(proba[np.arange(true.shape[0]), indices], eps, 1 - eps)
    return float(-np.mean(np.log(chosen)))
