"""Splitting arrays into random train and test subsets."""

import math
from typing import Any

import numpy as np

from mlfs._typing import ArrayLike, NDArray, RandomState
from mlfs.utils.validation import check_random_state, encode_labels

__all__ = ["train_test_split"]


def _check_size(name: str, value: float | int | None) -> None:
    """Check the type and range of one size argument (``None`` is allowed)."""
    if value is None:
        return
    # bool is a subclass of int, so True would otherwise pass as the size 1.
    if isinstance(value, bool) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise ValueError(
            f"{name} must be a float in (0, 1), an int or None, "
            f"got {type(value).__name__}."
        )
    # Written as a negated chain so that NaN is rejected too.
    if isinstance(value, float | np.floating) and not 0 < value < 1:
        raise ValueError(f"{name}={value} must be in the open interval (0, 1).")


def _resolve_sizes(
    n_samples: int, test_size: float | int | None, train_size: float | int | None
) -> tuple[int, int]:
    """Turn the ``test_size`` / ``train_size`` arguments into row counts.

    Follows scikit-learn: a float test size rounds up, a float train size
    rounds down, and a missing size is the complement of the other.

    Returns
    -------
    n_train, n_test : int
        Both at least 1, with ``n_train + n_test <= n_samples``.
    """
    _check_size("test_size", test_size)
    _check_size("train_size", train_size)
    if test_size is None and train_size is None:
        test_size = 0.25

    for name, size in (("test_size", test_size), ("train_size", train_size)):
        if isinstance(size, int | np.integer) and not 1 <= size <= n_samples - 1:
            raise ValueError(
                f"{name}={size} must be between 1 and n_samples - 1 = "
                f"{n_samples - 1} when given as an int."
            )

    if (
        isinstance(test_size, float | np.floating)
        and isinstance(train_size, float | np.floating)
        and train_size + test_size > 1
    ):
        raise ValueError(
            f"The sum train_size + test_size = {train_size + test_size} must "
            f"not exceed 1. Reduce test_size and/or train_size."
        )

    # Rounding in opposite directions is what scikit-learn does: the test set
    # is never empty and the train set never exceeds its requested share.
    n_test: int | None = None
    n_train: int | None = None
    if test_size is not None:
        if isinstance(test_size, float | np.floating):
            n_test = math.ceil(test_size * n_samples)
        else:
            n_test = int(test_size)
    if train_size is not None:
        if isinstance(train_size, float | np.floating):
            n_train = math.floor(train_size * n_samples)
        else:
            n_train = int(train_size)
    if n_train is None:
        assert n_test is not None
        n_train = n_samples - n_test
    elif n_test is None:
        n_test = n_samples - n_train

    if n_train + n_test > n_samples:
        raise ValueError(
            f"The sum of train and test sizes = {n_train + n_test} must not "
            f"exceed the number of samples {n_samples}. Reduce test_size "
            f"and/or train_size."
        )
    if n_train == 0:
        raise ValueError(
            f"With n_samples={n_samples}, test_size={test_size} and "
            f"train_size={train_size}, the train set would be empty. Decrease "
            f"test_size or increase train_size."
        )
    return n_train, n_test


def _approximate_mode(
    class_counts: NDArray[np.intp], n_draws: int, rng: np.random.Generator
) -> NDArray[np.intp]:
    """Split ``n_draws`` among classes in proportion to their sizes.

    Returns integer counts that sum to exactly ``n_draws``, never exceed
    ``class_counts`` and differ from the ideal proportional share by less than
    one. Rounding every share independently could miss the total (three
    classes of equal size and ``n_draws=2`` would give 1 + 1 + 1 = 3 with
    round-half-up, or 0 with floor), so shares are floored and the missing
    draws go to the classes with the largest fractional remainders, ties
    broken at random to avoid favouring low class indices.
    """
    share = class_counts / class_counts.sum() * n_draws
    floored = np.floor(share)
    need_to_add = int(n_draws - floored.sum())
    if need_to_add > 0:
        remainder = share - floored
        # Shuffle first, then stable-sort by decreasing remainder: equal
        # remainders end up in random order.
        order = rng.permutation(len(class_counts))
        by_remainder = order[np.argsort(-remainder[order], kind="stable")]
        floored[by_remainder[:need_to_add]] += 1
    return floored.astype(np.intp)


def _stratified_indices(
    stratify: ArrayLike,
    n_train: int,
    n_test: int,
    rng: np.random.Generator,
) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Draw train and test row indices that keep the class proportions."""
    labels = np.asarray(stratify)
    classes, encoded = encode_labels(labels)
    n_classes = len(classes)
    class_counts = np.bincount(encoded, minlength=n_classes)

    if np.min(class_counts) < 2:
        raise ValueError(
            "The least populated class in stratify has only 1 member, which "
            "is too few. The minimum number of members in any class cannot "
            "be less than 2."
        )
    if n_train < n_classes:
        raise ValueError(
            f"The train size = {n_train} must be greater than or equal to the "
            f"number of classes = {n_classes}."
        )
    if n_test < n_classes:
        raise ValueError(
            f"The test size = {n_test} must be greater than or equal to the "
            f"number of classes = {n_classes}."
        )

    train_per_class = _approximate_mode(class_counts, n_train, rng)
    # Test rows come from what the train allocation left over.
    test_per_class = _approximate_mode(class_counts - train_per_class, n_test, rng)

    train_parts: list[NDArray[np.intp]] = []
    test_parts: list[NDArray[np.intp]] = []
    for k in range(n_classes):
        rows = rng.permutation(np.flatnonzero(encoded == k))
        train_parts.append(rows[: train_per_class[k]])
        test_parts.append(
            rows[train_per_class[k] : train_per_class[k] + test_per_class[k]]
        )
    # Rows were concatenated class by class; shuffle so classes are mixed.
    train_idx = rng.permutation(np.concatenate(train_parts))
    test_idx = rng.permutation(np.concatenate(test_parts))
    return train_idx, test_idx


def train_test_split(
    *arrays: ArrayLike,
    test_size: float | int | None = None,
    train_size: float | int | None = None,
    random_state: RandomState = None,
    shuffle: bool = True,
    stratify: ArrayLike | None = None,
) -> list[NDArray[Any]]:
    r"""Split arrays into random train and test subsets.

    The same rows are selected from every array, so features and targets stay
    aligned. The semantics follow :func:`sklearn.model_selection.train_test_split`.

    Parameters
    ----------
    *arrays : array-like
        One or more arrays of the same length. Each is converted with
        :func:`numpy.asarray` (dtype is kept, so string labels stay strings)
        and indexed along axis 0. NaN values are not checked: this function
        only moves rows around.
    test_size : float or int, optional
        A float in ``(0, 1)`` is the share of rows in the test set, rounded
        up: :math:`n_{test} = \lceil test\_size \cdot n \rceil`. An int in
        ``[1, n_samples - 1]`` is the absolute number of test rows. If both
        sizes are ``None``, it is 0.25; otherwise ``None`` means the
        complement of ``train_size``.
    train_size : float or int, optional
        Same as ``test_size``, but a float is rounded down:
        :math:`n_{train} = \lfloor train\_size \cdot n \rfloor`. ``None`` means
        the complement of ``test_size``. If both are given they may add up to
        less than the whole data; the remaining rows are left out.
    random_state : int or numpy.random.Generator, optional
        Controls the shuffling. Pass an int for a reproducible split. The
        global NumPy random state is never used.
    shuffle : bool, default=True
        If False, the first ``n_train`` rows form the train set and the next
        ``n_test`` rows the test set, with no randomness.
    stratify : array-like of shape (n_samples,), optional
        Class labels. The class proportions of ``stratify`` are preserved in
        both subsets. Requires ``shuffle=True``.

    Returns
    -------
    splits : list of ndarray
        ``[a_train, a_test, b_train, b_test, ...]``, one train/test pair per
        input array, in order. The inputs are not modified; the outputs are
        copies.

    Raises
    ------
    ValueError
        If no array is given, an array is 0-dimensional or empty, the arrays
        differ in length, a size is invalid or leaves an empty train set,
        ``stratify`` is combined with ``shuffle=False``, or a class is too
        small to be split.

    Notes
    -----
    With ``stratify``, the number of train rows of class :math:`k` is chosen
    so that the counts :math:`m_k` sum to exactly :math:`n_{train}`:

    .. math::
        m_k = \lfloor n_{train} \, c_k / n \rfloor + \delta_k,

    where :math:`c_k` is the size of class :math:`k` and :math:`\delta_k \in
    \{0, 1\}` is 1 for the classes with the largest fractional remainders
    (ties broken at random), as many as needed to reach the total. The test
    counts are allocated the same way from the rows left over. Rows within
    each class are then drawn at random.

    The shuffled rows cannot match scikit-learn's: it uses a different random
    number generator. Sizes, the ``shuffle=False`` split and the per-class
    counts (up to the random tie-breaking) agree.

    Examples
    --------
    >>> import numpy as np
    >>> from mlfs.model_selection import train_test_split
    >>> X = np.arange(10).reshape(5, 2)
    >>> y = np.array([0, 1, 2, 3, 4])
    >>> X_train, X_test, y_train, y_test = train_test_split(
    ...     X, y, test_size=2, shuffle=False
    ... )
    >>> X_train
    array([[0, 1],
           [2, 3],
           [4, 5]])
    >>> y_test
    array([3, 4])

    With shuffling, only the sizes are fixed (the default test share is 0.25):

    >>> X_train, X_test = train_test_split(np.zeros((10, 2)), random_state=0)
    >>> X_train.shape, X_test.shape
    ((7, 2), (3, 2))
    """
    if len(arrays) == 0:
        raise ValueError("At least one array is required.")
    converted = [np.asarray(a) for a in arrays]
    if any(a.ndim == 0 for a in converted):
        raise ValueError("Arrays must have at least one dimension, got a 0D array.")
    n_samples = len(converted[0])
    if any(len(a) != n_samples for a in converted):
        lengths = [len(a) for a in converted]
        raise ValueError(f"Arrays have inconsistent numbers of samples: {lengths}.")
    if n_samples == 0:
        raise ValueError("Arrays contain 0 samples; at least 2 are required.")
    if stratify is not None and not shuffle:
        raise ValueError("Stratified splitting requires shuffle=True.")

    n_train, n_test = _resolve_sizes(n_samples, test_size, train_size)

    if not shuffle:
        train_idx = np.arange(n_train)
        test_idx = np.arange(n_train, n_train + n_test)
    else:
        rng = check_random_state(random_state)
        if stratify is None:
            permutation = rng.permutation(n_samples)
            test_idx = permutation[:n_test]
            train_idx = permutation[n_test : n_test + n_train]
        else:
            stratify_arr = np.asarray(stratify)
            if stratify_arr.ndim != 1 or len(stratify_arr) != n_samples:
                raise ValueError(
                    f"stratify must be a 1D array of length {n_samples}, "
                    f"got shape {stratify_arr.shape}."
                )
            train_idx, test_idx = _stratified_indices(
                stratify_arr, n_train, n_test, rng
            )

    result: list[NDArray[Any]] = []
    for a in converted:
        result.append(a[train_idx])
        result.append(a[test_idx])
    return result
