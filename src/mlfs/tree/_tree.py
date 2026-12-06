"""Tree container, greedy CART builder and prediction shared by both estimators."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from mlfs._typing import ArrayLike, FloatArray, NDArray
from mlfs.base import check_is_fitted
from mlfs.utils.validation import check_array, check_n_features

__all__: list[str] = []

# Impurities at or below this value count as zero (the same constant as
# scikit-learn's), so that a node whose targets differ only by rounding noise is
# treated as pure.
_EPS = float(np.finfo(np.float64).eps)

# Relative tolerance on impurity decreases, as a fraction of the node's weighted
# impurity. Two splits whose decreases differ by less than this are considered
# tied. Cumulative sums
# make mathematically equal decreases differ by rounding noise (about 1e-16
# relative), and an exact comparison would let that noise choose the split
# instead of the documented tie-breaking rule.
_GAIN_RTOL = 1e-10


@dataclass(frozen=True)
class Tree:
    """A binary decision tree stored as flat, parallel arrays.

    Node ``i`` is described by the ``i``-th entry of every array. Node 0 is the
    root, and nodes are numbered in depth-first order, left child first. This
    mirrors the ``tree_`` object of scikit-learn, which makes the two easy to
    compare.

    Attributes
    ----------
    children_left, children_right : ndarray of shape (n_nodes,)
        Index of the left and right child of each node, or ``-1`` for a leaf.
        The left child receives the samples with ``x[feature] <= threshold``.
    feature : ndarray of shape (n_nodes,)
        Index of the feature each node splits on, or ``-1`` for a leaf.
    threshold : ndarray of shape (n_nodes,)
        Split threshold of each node, or ``nan`` for a leaf.
    value : ndarray of shape (n_nodes, n_values)
        What each node predicts. For a classifier, the number of training
        samples of each class that reached the node (``n_values`` is the number
        of classes). For a regressor, the mean target of those samples
        (``n_values`` is 1).
    impurity : ndarray of shape (n_nodes,)
        Impurity of the training samples that reached each node.
    n_node_samples : ndarray of shape (n_nodes,)
        Number of training samples that reached each node.
    max_depth : int
        Depth of the deepest node. The root has depth 0.
    """

    children_left: NDArray[np.intp]
    children_right: NDArray[np.intp]
    feature: NDArray[np.intp]
    threshold: FloatArray
    value: FloatArray
    impurity: FloatArray
    n_node_samples: NDArray[np.intp]
    max_depth: int

    @property
    def node_count(self) -> int:
        """Total number of nodes, internal and leaves."""
        return int(self.children_left.shape[0])

    @property
    def n_leaves(self) -> int:
        """Number of leaves."""
        return int(np.count_nonzero(self.children_left == -1))

    def apply(self, X: FloatArray) -> NDArray[np.intp]:
        """Return the index of the leaf that each row of ``X`` falls in."""
        rows = np.arange(X.shape[0])
        node = np.zeros(X.shape[0], dtype=np.intp)
        # Every sample moves one level down per iteration, all at once. A tree
        # of depth D needs D iterations, whatever the number of samples, and
        # samples that already reached a leaf stay there.
        for _ in range(self.max_depth):
            left = self.children_left[node]
            is_internal = left != -1
            # For leaves, feature is -1 (the last column) and threshold is nan;
            # the comparison result is discarded by ``is_internal`` below.
            goes_left = X[rows, self.feature[node]] <= self.threshold[node]
            child = np.where(goes_left, left, self.children_right[node])
            node = np.where(is_internal, child, node)
        return node


def _is_int(value: Any) -> bool:
    # bool is a subclass of int, but ``max_depth=True`` is certainly a mistake.
    return isinstance(value, int | np.integer) and not isinstance(value, bool)


def _check_params(
    criterion: Any,
    criteria: tuple[str, ...],
    max_depth: Any,
    min_samples_split: Any,
    min_samples_leaf: Any,
) -> None:
    """Raise ``ValueError`` if a hyperparameter has an invalid value."""
    if criterion not in criteria:
        options = " or ".join(repr(c) for c in criteria)
        raise ValueError(f"criterion must be {options}, got {criterion!r}.")
    if max_depth is not None and (not _is_int(max_depth) or max_depth < 1):
        raise ValueError(
            f"max_depth must be None or an integer >= 1, got {max_depth!r}."
        )
    if not _is_int(min_samples_split) or min_samples_split < 2:
        raise ValueError(
            f"min_samples_split must be an integer >= 2, got {min_samples_split!r}."
        )
    if not _is_int(min_samples_leaf) or min_samples_leaf < 1:
        raise ValueError(
            f"min_samples_leaf must be an integer >= 1, got {min_samples_leaf!r}."
        )


def _node_targets(y: NDArray[Any], n_classes: int | None) -> FloatArray:
    """Return the per-sample statistics whose sums determine a node's impurity.

    For classification this is the one-hot encoding of the labels, so that a
    sum over samples is a vector of class counts. For regression it is the
    pair ``(y - mean, (y - mean)^2)``, so that a sum over samples gives the
    sum and the sum of squares of the centred targets.

    Centring by the node's mean matters: ``sum(y^2) - sum(y)^2 / n`` loses all
    precision when the targets are large compared with their spread (for
    example ``y`` around 1e8 with a spread of 1), which would corrupt the
    impurity decrease.
    """
    if n_classes is not None:
        onehot: FloatArray = np.eye(n_classes)[y]
        return onehot
    centred = y - y.mean()
    stats: FloatArray = np.column_stack([centred, centred**2])
    return stats


def _weighted_impurity(stats: FloatArray, n: FloatArray, criterion: str) -> FloatArray:
    r"""Return ``n * impurity`` of nodes described by summed statistics.

    Parameters
    ----------
    stats : ndarray of shape (n_nodes, n_stats)
        Row sums of :func:`_node_targets` over each node's samples.
    n : ndarray of shape (n_nodes,)
        Number of samples of each node, at least 1.
    criterion : {"gini", "entropy", "squared_error"}
        The impurity measure.
    """
    if criterion == "squared_error":
        # n * MSE = sum(c^2) - (sum c)^2 / n for the centred targets c.
        cost: FloatArray = stats[:, 1] - stats[:, 0] ** 2 / n
        return cost
    counts = stats
    if criterion == "gini":
        # n * (1 - sum_k (c_k / n)^2) = n - sum_k c_k^2 / n
        cost = n - (counts**2).sum(axis=1) / n
        return cost
    # Entropy: -n * sum_k p_k log2(p_k), where classes with c_k = 0 add 0.
    # Replacing zero counts by 1 only avoids log2(0); their term is multiplied
    # by c_k = 0 anyway.
    safe = np.where(counts > 0, counts, 1.0)
    cost = -(counts * np.log2(safe / n[:, None])).sum(axis=1)
    return cost


def _best_split(
    X: FloatArray,
    T: FloatArray,
    criterion: str,
    min_samples_leaf: int,
    parent_cost: float,
) -> tuple[int, float, float] | None:
    """Find the split with the largest weighted impurity decrease.

    Parameters
    ----------
    X : ndarray of shape (n, n_features)
        Features of the node's samples.
    T : ndarray of shape (n, n_stats)
        :func:`_node_targets` of the node's samples.
    criterion : str
        The impurity measure.
    min_samples_leaf : int
        Minimum number of samples on each side of the split.
    parent_cost : float
        ``n * impurity`` of the node.

    Returns
    -------
    split : tuple of (feature, threshold, decrease) or None
        The best split, or None if no valid split exists (every feature is
        constant, or ``min_samples_leaf`` cannot be met). The best split is
        returned even if it does not decrease the impurity, as in
        scikit-learn: on XOR-like data a useless first split enables perfect
        ones below it.
        Among splits whose decreases are equal within a small relative
        tolerance, the one on the lowest feature index wins, then the one with
        the lowest threshold.
    """
    n = X.shape[0]
    # Candidate i splits sorted samples [0..i] from [i+1..n-1]. Both sides need
    # at least min_samples_leaf samples, which restricts i to [first, last).
    first = min_samples_leaf - 1
    last = n - min_samples_leaf
    if first >= last:
        return None
    n_left = np.arange(first + 1, last + 1, dtype=np.float64)
    n_right = n - n_left
    total = T.sum(axis=0)
    tol = _GAIN_RTOL * parent_cost

    best: tuple[int, float] | None = None
    best_cost = np.inf
    for feature in range(X.shape[1]):
        order = np.argsort(X[:, feature], kind="stable")
        sorted_x = X[order, feature]
        lower = sorted_x[first:last]
        upper = sorted_x[first + 1 : last + 1]
        # Only a gap between two distinct values separates the samples;
        # a constant feature has no valid candidate.
        valid = lower < upper
        if not valid.any():
            continue
        # Cumulative sums turn "statistics of the left side for every
        # candidate threshold" into one pass: row i of the cumulative sum is the
        # statistic of samples [0..i]; the right side is the total minus it.
        left = np.cumsum(T[order], axis=0)[first:last]
        cost = _weighted_impurity(left, n_left, criterion) + _weighted_impurity(
            total - left, n_right, criterion
        )
        cost = np.where(valid, cost, np.inf)
        # Take the first (lowest-threshold) candidate within the tolerance of
        # the minimum, not the arg-minimum, so rounding noise cannot decide
        # between mathematically equal candidates.
        k = int(np.flatnonzero(cost <= np.min(cost) + tol)[0])
        # Strictly better beyond the tolerance, so that on a tie the lower
        # feature index (found first) is kept.
        if cost[k] < best_cost - tol:
            best_cost = float(cost[k])
            threshold = float(lower[k] / 2 + upper[k] / 2)
            # The midpoint of two adjacent floats can round up to the larger
            # one, which would send both to the left.
            if threshold >= upper[k]:
                threshold = float(lower[k])
            best = (feature, threshold)

    if best is None:
        return None
    # A split that gains nothing can come out a hair below zero from rounding;
    # clipping keeps feature importances non-negative.
    return best[0], best[1], max(parent_cost - best_cost, 0.0)


def build_tree(
    X: FloatArray,
    y: NDArray[Any],
    *,
    n_classes: int | None,
    criterion: str,
    max_depth: int | None,
    min_samples_split: int,
    min_samples_leaf: int,
) -> tuple[Tree, FloatArray]:
    """Grow a CART tree greedily and return it with its feature importances.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
        Validated training data.
    y : ndarray of shape (n_samples,)
        Class indices in ``0..n_classes-1`` if ``n_classes`` is given,
        otherwise float targets.
    n_classes : int or None
        Number of classes for classification, None for regression.
    criterion, max_depth, min_samples_split, min_samples_leaf
        Validated hyperparameters.

    Returns
    -------
    tree : Tree
    importances : ndarray of shape (n_features,)
        Normalized total impurity decrease of each feature (all zeros if the
        tree is a single leaf).
    """
    children_left: list[int] = []
    children_right: list[int] = []
    features: list[int] = []
    thresholds: list[float] = []
    values: list[FloatArray] = []
    impurities: list[float] = []
    n_samples: list[int] = []
    importances = np.zeros(X.shape[1])
    deepest = 0

    # Explicit stack instead of recursion, so deep trees cannot hit Python's
    # recursion limit. Each entry: samples, depth, parent node, side.
    stack: list[tuple[NDArray[np.intp], int, int, bool]] = [
        (np.arange(X.shape[0]), 0, -1, False)
    ]
    while stack:
        idx, depth, parent, is_left = stack.pop()
        node = len(features)
        if parent >= 0:
            (children_left if is_left else children_right)[parent] = node
        deepest = max(deepest, depth)

        n = idx.shape[0]
        T = _node_targets(y[idx], n_classes)
        node_cost = float(
            _weighted_impurity(T.sum(axis=0)[None, :], np.array([float(n)]), criterion)[
                0
            ]
        )
        impurity = node_cost / n
        children_left.append(-1)
        children_right.append(-1)
        features.append(-1)
        thresholds.append(np.nan)
        values.append(
            T.sum(axis=0) if n_classes is not None else np.array([y[idx].mean()])
        )
        impurities.append(impurity)
        n_samples.append(n)

        # A node is a leaf if it is deep enough, too small to split, or pure.
        if (max_depth is not None and depth >= max_depth) or n < min_samples_split:
            continue
        if impurity <= _EPS:
            continue
        split = _best_split(X[idx], T, criterion, min_samples_leaf, node_cost)
        if split is None:
            continue

        feature, threshold, gain = split
        features[node] = feature
        thresholds[node] = threshold
        importances[feature] += gain
        goes_left = X[idx, feature] <= threshold
        # Pushed right first, so the left child is popped (and numbered) first.
        stack.append((idx[~goes_left], depth + 1, node, False))
        stack.append((idx[goes_left], depth + 1, node, True))

    tree = Tree(
        children_left=np.array(children_left, dtype=np.intp),
        children_right=np.array(children_right, dtype=np.intp),
        feature=np.array(features, dtype=np.intp),
        threshold=np.array(thresholds, dtype=np.float64),
        value=np.array(values, dtype=np.float64),
        impurity=np.array(impurities, dtype=np.float64),
        n_node_samples=np.array(n_samples, dtype=np.intp),
        max_depth=deepest,
    )
    total = importances.sum()
    if total > 0:
        importances = importances / total
    return tree, importances


class _TreeMixin:
    """Attributes and methods shared by both tree estimators."""

    criterion: str
    max_depth: int | None
    min_samples_split: int
    min_samples_leaf: int
    tree_: Tree
    n_features_in_: int
    feature_importances_: FloatArray
    _CRITERIA: tuple[str, ...]

    def _check_params(self) -> None:
        _check_params(
            self.criterion,
            self._CRITERIA,
            self.max_depth,
            self.min_samples_split,
            self.min_samples_leaf,
        )

    def _grow(self, X: FloatArray, y: NDArray[Any], n_classes: int | None) -> None:
        """Build the tree and store the attributes common to both estimators."""
        self.tree_, self.feature_importances_ = build_tree(
            X,
            y,
            n_classes=n_classes,
            criterion=self.criterion,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
        )
        self.n_features_in_ = X.shape[1]

    def _apply(self, X: ArrayLike) -> NDArray[np.intp]:
        check_is_fitted(self)  # type: ignore[arg-type]
        X_checked = check_array(X)
        check_n_features(X_checked, self.n_features_in_)
        return self.tree_.apply(X_checked)

    def apply(self, X: ArrayLike) -> NDArray[np.intp]:
        """Return the index of the leaf each sample falls in.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to route through the tree.

        Returns
        -------
        leaves : ndarray of shape (n_samples,)
            Node indices, usable to index the arrays of ``tree_``.

        Raises
        ------
        NotFittedError
            If the model has not been fitted.
        ValueError
            If ``X`` is invalid or has a different number of features than
            the data seen during ``fit``.
        """
        return self._apply(X)

    def get_depth(self) -> int:
        """Return the depth of the tree: the length of its longest path.

        A tree made of the root alone has depth 0. This is a method, like in
        scikit-learn, and not an attribute, so that it can never disagree with
        ``tree_``.

        Raises
        ------
        NotFittedError
            If the model has not been fitted.
        """
        check_is_fitted(self)  # type: ignore[arg-type]
        return self.tree_.max_depth

    def get_n_leaves(self) -> int:
        """Return the number of leaves of the tree.

        Raises
        ------
        NotFittedError
            If the model has not been fitted.
        """
        check_is_fitted(self)  # type: ignore[arg-type]
        return self.tree_.n_leaves
