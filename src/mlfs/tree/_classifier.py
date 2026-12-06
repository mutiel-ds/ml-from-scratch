"""Decision tree classifier (CART)."""

from typing import Any, Self

import numpy as np

from mlfs._typing import ArrayLike, FloatArray, NDArray
from mlfs.base import BaseClassifier
from mlfs.tree._tree import _TreeMixin
from mlfs.utils.validation import check_X_y, encode_labels

__all__ = ["DecisionTreeClassifier"]


class DecisionTreeClassifier(_TreeMixin, BaseClassifier):
    r"""Classification tree grown greedily with the CART algorithm.

    The tree partitions the feature space with axis-aligned binary splits
    :math:`x_f \le t`. Every leaf predicts the most frequent class among the
    training samples that reach it.

    **Impurity.** Let :math:`p_k` be the fraction of the samples of a node
    that belong to class :math:`k`. The node's impurity :math:`I` is zero when
    the node is pure and grows with the mix of classes:

    .. math::

        I_{\text{gini}} = 1 - \sum_k p_k^2, \qquad
        I_{\text{entropy}} = -\sum_k p_k \log_2 p_k .

    **Split quality.** Splitting a node with :math:`n` samples into a left
    child with :math:`n_L` samples and a right child with :math:`n_R` samples
    gives the weighted impurity decrease

    .. math::

        \Delta = n \, I - n_L \, I_L - n_R \, I_R .

    **Greedy recursive partitioning.** Starting at the root with all samples,
    the algorithm tries every feature :math:`f` and every threshold :math:`t`
    halfway between two consecutive distinct values of that feature, keeps the
    split with the largest :math:`\Delta`, and repeats on both children. It is
    greedy because each split is chosen for its immediate decrease only: finding
    the best whole tree is NP-hard, and a split that looks useless alone (as in
    XOR-like data) can enable very good ones below it. The cost of the search is
    kept low by sorting each feature once per node and updating the class
    counts with cumulative sums, so all thresholds of a feature are scored in
    one vectorized pass.

    **Stopping rules.** A node becomes a leaf when any of these holds: its
    depth is ``max_depth``; it has fewer than ``min_samples_split`` samples; it
    is pure; or no split leaves ``min_samples_leaf`` samples on each side. As in
    scikit-learn, an impure node is split even if the best split does not
    decrease the impurity, so that XOR-like data can be learned. With no limits
    the tree therefore fits the training data perfectly (unless identical
    samples have different labels), which is why unrestricted trees overfit.

    Parameters
    ----------
    criterion : {"gini", "entropy"}, default="gini"
        The impurity measure. ``"entropy"`` uses base-2 logarithms.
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
        ``feature``, ``threshold``, ``value`` (class counts per node),
        ``impurity`` and ``n_node_samples``. Leaves have ``-1`` as children and
        feature, and ``nan`` as threshold.
    classes_ : ndarray of shape (n_classes,)
        The sorted class labels.
    n_classes_ : int
        Number of classes.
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
    threshold. When two classes have the same count in a leaf, the first in
    ``classes_`` is predicted.

    ``min_samples_split`` and ``min_samples_leaf`` accept integers only, not
    the fractions of the dataset that scikit-learn also allows. The methods
    ``get_depth`` and ``get_n_leaves`` are used instead of attributes, as in
    scikit-learn, so they cannot disagree with ``tree_``.

    Examples
    --------
    >>> from mlfs.tree import DecisionTreeClassifier
    >>> X = [[1.0], [2.0], [3.0], [10.0], [11.0], [12.0]]
    >>> model = DecisionTreeClassifier().fit(X, [0, 0, 0, 1, 1, 1])

    One split separates the classes, halfway between 3 and 10:

    >>> model.tree_.threshold[:1].tolist()
    [6.5]
    >>> model.predict([[2.5], [9.0]])
    array([0, 1])
    >>> model.get_depth(), model.get_n_leaves()
    (1, 2)
    >>> model.feature_importances_
    array([1.])
    """

    _CRITERIA = ("gini", "entropy")

    classes_: NDArray[Any]
    n_classes_: int

    def __init__(
        self,
        criterion: str = "gini",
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
            Labels, of any sortable type, for example integers or strings. A
            single class is allowed and gives a tree with one leaf.

        Returns
        -------
        self : DecisionTreeClassifier
            The fitted estimator.

        Raises
        ------
        ValueError
            If a hyperparameter or the data is invalid.
        """
        self._check_params()
        X_checked, y_checked = check_X_y(X, y, y_numeric=False)
        self.classes_, indices = encode_labels(y_checked)
        self.n_classes_ = len(self.classes_)
        self._grow(X_checked, indices, self.n_classes_)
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
            Column ``k`` is the fraction of training samples of class
            ``classes_[k]`` in the leaf each sample falls in. Each row sums
            to 1.

        Raises
        ------
        NotFittedError
            If the model has not been fitted.
        ValueError
            If ``X`` is invalid or has a different number of features than
            the data seen during ``fit``.
        """
        leaves = self._apply(X)  # also checks that the model is fitted
        counts = self.tree_.value[leaves]
        proba: FloatArray = counts / counts.sum(axis=1, keepdims=True)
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
            The majority class of the leaf each sample falls in, taken from
            ``classes_``.

        Raises
        ------
        NotFittedError
            If the model has not been fitted.
        ValueError
            If ``X`` is invalid or has a different number of features than
            the data seen during ``fit``.
        """
        leaves = self._apply(X)  # also checks that the model is fitted
        counts = self.tree_.value[leaves]
        # argmax returns the first maximum, which is the tie-breaking rule.
        labels: NDArray[Any] = self.classes_[np.argmax(counts, axis=1)]
        return labels
