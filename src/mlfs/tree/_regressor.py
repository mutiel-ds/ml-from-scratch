"""Decision tree regressor (CART)."""

from typing import Self

from mlfs._typing import ArrayLike, FloatArray
from mlfs.base import BaseRegressor
from mlfs.tree._tree import _TreeMixin
from mlfs.utils.validation import check_X_y

__all__ = ["DecisionTreeRegressor"]


class DecisionTreeRegressor(_TreeMixin, BaseRegressor):
    r"""Regression tree grown greedily with the CART algorithm.

    The tree partitions the feature space with axis-aligned binary splits
    :math:`x_f \le t`, and every leaf predicts the mean target of the training
    samples that reach it.

    **Impurity.** The impurity of a node is the mean squared error of its
    targets around their mean :math:`\bar y`:

    .. math::

        I = \frac{1}{n} \sum_{i=1}^{n} (y_i - \bar y)^2 .

    **Split quality.** Splitting a node of :math:`n` samples into children of
    :math:`n_L` and :math:`n_R` samples gives the weighted impurity decrease

    .. math::

        \Delta = n \, I - n_L \, I_L - n_R \, I_R ,

    which is the reduction of the total squared error obtained by predicting
    each child's mean instead of the parent's.

    **Greedy recursive partitioning.** Starting at the root, the algorithm
    tries every feature and every threshold halfway between two consecutive
    distinct values, keeps the split with the largest :math:`\Delta` and
    repeats on both children. It is greedy because each split is chosen for its
    immediate decrease only; the globally best tree cannot be found
    efficiently. All thresholds of a feature are scored in one vectorized pass
    from cumulative sums of the sorted targets and of their squares.

    **Stopping rules.** A node becomes a leaf when its depth is ``max_depth``;
    it has fewer than ``min_samples_split`` samples; its targets are all equal;
    or no split leaves ``min_samples_leaf`` samples on each side. As in
    scikit-learn, a node is split even if the best split does not decrease the
    impurity. With no limits the tree interpolates the training data, which
    overfits noisy targets.

    Parameters
    ----------
    criterion : {"squared_error"}, default="squared_error"
        The impurity measure. Only the squared error is supported.
    max_depth : int or None, default=None
        Maximum depth of the tree, an integer ``>= 1``, with the root at depth
        0. None grows the tree until the other rules stop it.
    min_samples_split : int, default=2
        Minimum number of samples a node needs to be split, an integer
        ``>= 2``.
    min_samples_leaf : int, default=1
        Minimum number of samples on each side of a split, an integer ``>= 1``.

    Attributes
    ----------
    tree_ : Tree
        The fitted tree as flat arrays: ``children_left``, ``children_right``,
        ``feature``, ``threshold``, ``value`` (shape ``(n_nodes, 1)``, the mean
        target of each node), ``impurity`` and ``n_node_samples``. Leaves have
        ``-1`` as children and feature, and ``nan`` as threshold.
    n_features_in_ : int
        Number of features seen during ``fit``.
    feature_importances_ : ndarray of shape (n_features,)
        Total weighted impurity decrease brought by each feature, normalized
        to sum to 1 (all zeros if the tree is a single leaf).

    Notes
    -----
    Ties are resolved deterministically, unlike in scikit-learn, which
    shuffles the features. Among splits whose impurity decreases are equal
    (within a relative tolerance of ``1e-10``, to absorb rounding noise), the
    one on the lowest feature index wins, then the one with the lowest
    threshold.

    ``min_samples_split`` and ``min_samples_leaf`` accept integers only, not
    the fractions of the dataset that scikit-learn also allows. The methods
    ``get_depth`` and ``get_n_leaves`` are used instead of attributes, as in
    scikit-learn, so they cannot disagree with ``tree_``.

    Examples
    --------
    >>> from mlfs.tree import DecisionTreeRegressor
    >>> X = [[0.0], [1.0], [2.0], [3.0]]
    >>> model = DecisionTreeRegressor(max_depth=1).fit(X, [1.0, 3.0, 10.0, 14.0])

    The best single split is halfway between 1 and 2, which leaves the means 2
    and 12 on each side:

    >>> model.tree_.threshold[:1].tolist()
    [1.5]
    >>> model.predict([[0.4], [2.6]])
    array([ 2., 12.])
    """

    _CRITERIA = ("squared_error",)

    def __init__(
        self,
        criterion: str = "squared_error",
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
    ) -> None:
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Grow the tree on the training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : array-like of shape (n_samples,)
            Target values.

        Returns
        -------
        self : DecisionTreeRegressor
            The fitted estimator.

        Raises
        ------
        ValueError
            If a hyperparameter or the data is invalid.
        """
        self._check_params()
        X_checked, y_checked = check_X_y(X, y)
        self._grow(X_checked, y_checked, None)
        return self

    def predict(self, X: ArrayLike) -> FloatArray:
        """Predict the target of each sample of ``X``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to predict.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            The mean target of the leaf each sample falls in.

        Raises
        ------
        NotFittedError
            If the model has not been fitted.
        ValueError
            If ``X`` is invalid or has a different number of features than
            the data seen during ``fit``.
        """
        leaves = self._apply(X)  # also checks that the model is fitted
        y_pred: FloatArray = self.tree_.value[leaves, 0]
        return y_pred
