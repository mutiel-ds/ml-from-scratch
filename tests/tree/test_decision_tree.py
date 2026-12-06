"""Tests for mlfs.tree.DecisionTreeClassifier and DecisionTreeRegressor."""

import re
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from sklearn.tree import DecisionTreeClassifier as SklearnDecisionTreeClassifier
from sklearn.tree import DecisionTreeRegressor as SklearnDecisionTreeRegressor

from mlfs._typing import FloatArray, NDArray
from mlfs.exceptions import NotFittedError
from mlfs.tree import DecisionTreeClassifier, DecisionTreeRegressor
from mlfs.tree._tree import Tree, _best_split, _node_targets, _weighted_impurity
from mlfs.utils.estimator_checks import check_estimator

ESTIMATORS = [DecisionTreeClassifier, DecisionTreeRegressor]
ESTIMATOR_IDS = ["classifier", "regressor"]
Estimator = DecisionTreeClassifier | DecisionTreeRegressor


def _exactly(message: str) -> str:
    """Return a ``match`` pattern that requires the whole message to be equal."""
    return f"^{re.escape(message)}$"


def _float32_exact(X: FloatArray) -> FloatArray:
    """Round to float32 and back.

    scikit-learn stores X as float32 internally, so on such values both
    libraries see exactly the same numbers.
    """
    rounded: FloatArray = X.astype(np.float32).astype(np.float64)
    return rounded


def _random_data(
    n_samples: int = 300, n_features: int = 5
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Continuous features (no gain ties with probability 1), targets, queries."""
    rng = np.random.default_rng(0)
    X = _float32_exact(rng.normal(size=(n_samples, n_features)))
    y = np.sin(2 * X[:, 0]) + X[:, -1] ** 2 + 0.3 * rng.normal(size=n_samples)
    queries = _float32_exact(rng.normal(size=(100, n_features)))
    return X, y, queries


def _three_class_labels(X: FloatArray, seed: int = 1) -> NDArray[Any]:
    """Three string classes ("ant" < "bee" < "cat") that depend on X, with noise."""
    rng = np.random.default_rng(seed)
    score = X[:, 0] + 0.5 * X[:, -1] + 0.7 * rng.normal(size=X.shape[0])
    index = (score > -0.4).astype(int) + (score > 0.5).astype(int)
    labels: NDArray[Any] = np.array(["ant", "bee", "cat"])[index]
    return labels


# --- Contract ---------------------------------------------------------------


@pytest.mark.parametrize("estimator_class", ESTIMATORS, ids=ESTIMATOR_IDS)
@pytest.mark.parametrize(
    "params",
    [
        {},
        {"max_depth": 1},
        {"min_samples_leaf": 3},
        {"min_samples_split": 10},
        {"max_depth": 4, "min_samples_leaf": 2, "min_samples_split": 6},
    ],
    ids=["defaults", "depth-1", "leaf-3", "split-10", "combined"],
)
def test_tree_satisfies_estimator_contract(
    estimator_class: type[Estimator], params: dict[str, Any]
) -> None:
    check_estimator(estimator_class(**params))


def test_classifier_with_entropy_satisfies_estimator_contract() -> None:
    check_estimator(DecisionTreeClassifier(criterion="entropy"))


@pytest.mark.parametrize(
    ("estimator_class", "criterion"),
    [(DecisionTreeClassifier, "gini"), (DecisionTreeRegressor, "squared_error")],
    ids=ESTIMATOR_IDS,
)
def test_tree_default_hyperparameters(
    estimator_class: type[Estimator], criterion: str
) -> None:
    assert estimator_class().get_params() == {
        "criterion": criterion,
        "max_depth": None,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
    }


# --- Known answers ----------------------------------------------------------


def test_classifier_one_threshold_separates_two_classes_halfway() -> None:
    model = DecisionTreeClassifier().fit(
        [[1.0], [2.0], [3.0], [10.0], [11.0], [12.0]], [0, 0, 0, 1, 1, 1]
    )

    # The gap is between 3 and 10, so the threshold is (3 + 10) / 2 = 6.5.
    assert model.tree_.threshold[0] == 6.5
    assert model.tree_.feature.tolist() == [0, -1, -1]
    assert model.tree_.children_left.tolist() == [1, -1, -1]
    assert model.tree_.children_right.tolist() == [2, -1, -1]
    assert model.predict([[0.0], [6.0], [7.0], [100.0]]).tolist() == [0, 0, 1, 1]


def test_classifier_sample_equal_to_threshold_goes_left() -> None:
    model = DecisionTreeClassifier().fit([[1.0], [2.0]], ["a", "b"])

    # The threshold is 1.5 and the rule is x <= threshold.
    assert model.predict([[1.5], [1.5000001]]).tolist() == ["a", "b"]
    assert model.apply([[1.5], [1.5000001]]).tolist() == [1, 2]


def test_threshold_between_adjacent_floats_still_separates_the_samples() -> None:
    # low has an odd last mantissa bit, so the exact midpoint ties up to high.
    low = float(np.nextafter(1.0, 2.0))
    high = float(np.nextafter(low, 2.0))

    model = DecisionTreeClassifier().fit([[low], [high]], ["a", "b"])

    # The midpoint of two neighbouring floats rounds to one of them. It must be
    # the lower one, or both samples would go left.
    assert model.tree_.threshold[0] == low
    assert model.predict([[low], [high]]).tolist() == ["a", "b"]


def test_classifier_pure_node_becomes_a_leaf() -> None:
    model = DecisionTreeClassifier().fit([[1.0], [2.0], [3.0], [4.0]], [0, 0, 1, 1])

    # After the first split both children are pure: three nodes in total.
    assert model.tree_.node_count == 3
    assert model.get_depth() == 1
    assert model.get_n_leaves() == 2
    assert model.tree_.impurity.tolist() == [0.5, 0.0, 0.0]


def test_classifier_node_values_are_class_counts_and_impurities_are_gini() -> None:
    model = DecisionTreeClassifier().fit([[1.0], [2.0], [3.0], [4.0]], [0, 0, 0, 1])

    # Root: 3 and 1 samples, gini 1 - (3/4)^2 - (1/4)^2 = 3/8. Both children pure.
    assert model.tree_.value.tolist() == [[3.0, 1.0], [3.0, 0.0], [0.0, 1.0]]
    np.testing.assert_allclose(model.tree_.impurity, [3 / 8, 0.0, 0.0])
    assert model.tree_.n_node_samples.tolist() == [4, 3, 1]


def test_classifier_entropy_impurity_is_base_two() -> None:
    model = DecisionTreeClassifier(criterion="entropy").fit(
        [[1.0], [2.0], [3.0], [4.0]], [0, 0, 1, 1]
    )

    # A 50/50 node has entropy exactly 1 bit.
    assert model.tree_.impurity[0] == 1.0


def test_best_split_gini_decrease_matches_hand_computation() -> None:
    X = np.array([[1.0], [2.0], [3.0], [4.0]])
    T = np.eye(2)[[0, 0, 0, 1]]
    parent_cost = 4 * (1 - (3 / 4) ** 2 - (1 / 4) ** 2)  # n * gini = 1.5

    split = _best_split(X, T, "gini", 1, parent_cost)

    # Cutting between 3 and 4 leaves two pure children: decrease 1.5 - 0 - 0.
    # Cutting between 2 and 3 would leave n_R * I_R = 2 * 0.5 = 1: decrease 0.5.
    assert split is not None
    assert split[:2] == (0, 3.5)
    assert split[2] == pytest.approx(1.5, rel=1e-12)


def test_best_split_entropy_decrease_matches_hand_computation() -> None:
    X = np.array([[1.0], [2.0], [3.0], [4.0]])
    T = np.eye(2)[[0, 0, 0, 1]]
    # H = -(3/4) log2(3/4) - (1/4) log2(1/4) = 2 - (3/4) log2(3), so
    # n * H = 8 - 3 log2(3).
    n_times_entropy = float(8 - 3 * np.log2(3))

    split = _best_split(X, T, "entropy", 1, n_times_entropy)

    # The best split leaves two pure children, so the decrease is all of n * H.
    assert split is not None
    assert split[:2] == (0, 3.5)
    np.testing.assert_allclose(split[2], n_times_entropy, rtol=1e-12)


def test_best_split_squared_error_decrease_matches_hand_computation() -> None:
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([1.0, 3.0, 10.0, 14.0])
    # Mean 7: squared errors 36 + 16 + 9 + 49 = 110.

    split = _best_split(X, _node_targets(y, None), "squared_error", 1, 110.0)

    # Threshold 1.5: left {1, 3} has mean 2 and SSE 2; right {10, 14} has mean
    # 12 and SSE 8. The decrease is 110 - 2 - 8 = 100.
    assert split is not None
    assert split[:2] == (0, 1.5)
    assert split[2] == pytest.approx(100.0, rel=1e-12)


def test_best_split_respects_min_samples_leaf() -> None:
    X = np.arange(1.0, 7.0)[:, None]
    T = np.eye(2)[[0, 1, 1, 1, 1, 1]]
    parent_cost = 6 * (1 - (1 / 6) ** 2 - (5 / 6) ** 2)  # 5/3

    unrestricted = _best_split(X, T, "gini", 1, parent_cost)
    restricted = _best_split(X, T, "gini", 2, parent_cost)

    # With one sample allowed per side, isolating the 0 gives the best split
    # (threshold 1.5). With at least 2 per side, cutting after 2 samples
    # leaves costs 2 * 1/2 + 4 * 0 = 1, so the decrease is 5/3 - 1 = 2/3.
    assert unrestricted is not None
    assert unrestricted[:2] == (0, 1.5)
    assert restricted is not None
    assert restricted[:2] == (0, 2.5)
    assert restricted[2] == pytest.approx(2 / 3, rel=1e-12)


def test_best_split_with_constant_feature_returns_none() -> None:
    X = np.ones((4, 1))
    T = np.eye(2)[[0, 1, 0, 1]]

    assert _best_split(X, T, "gini", 1, 2.0) is None


def test_best_split_with_too_few_samples_for_min_samples_leaf_returns_none() -> None:
    X = np.arange(4.0)[:, None]
    T = np.eye(2)[[0, 0, 1, 1]]

    assert _best_split(X, T, "gini", 3, 2.0) is None


@pytest.mark.parametrize(
    ("criterion", "counts", "expected"),
    [
        ("gini", [[3.0, 1.0]], 1.5),  # 4 * (1 - 9/16 - 1/16)
        ("gini", [[2.0, 2.0, 2.0]], 4.0),  # 6 * (1 - 3 * 1/9)
        ("entropy", [[1.0, 1.0]], 2.0),  # 2 samples * 1 bit
        ("entropy", [[4.0, 0.0]], 0.0),  # a pure node has no entropy
        ("entropy", [[2.0, 2.0, 2.0, 2.0]], 16.0),  # 8 samples * 2 bits
    ],
    ids=["gini-3-1", "gini-uniform-3", "entropy-1-1", "entropy-pure", "entropy-4-way"],
)
def test_weighted_impurity_matches_hand_values(
    criterion: str, counts: list[list[float]], expected: float
) -> None:
    stats = np.array(counts)

    cost = _weighted_impurity(stats, stats.sum(axis=1), criterion)

    np.testing.assert_allclose(cost, [expected], rtol=1e-12)


def test_regressor_fits_piecewise_constant_function_exactly() -> None:
    model = DecisionTreeRegressor().fit(
        [[0.0], [1.0], [2.0], [3.0]], [1.0, 1.0, 5.0, 5.0]
    )

    assert model.tree_.threshold[0] == 1.5
    assert model.predict([[0.2], [2.7]]).tolist() == [1.0, 5.0]
    assert model.get_n_leaves() == 2


def test_regressor_node_values_and_impurities_are_means_and_mses() -> None:
    model = DecisionTreeRegressor(max_depth=1).fit(
        [[0.0], [1.0], [2.0], [3.0]], [1.0, 3.0, 10.0, 14.0]
    )

    # Means 7, 2, 12. MSE: 110 / 4 = 27.5; 2 / 2 = 1; 8 / 2 = 4.
    np.testing.assert_allclose(model.tree_.value[:, 0], [7.0, 2.0, 12.0])
    np.testing.assert_allclose(model.tree_.impurity, [27.5, 1.0, 4.0])
    assert model.tree_.value.shape == (3, 1)


def test_feature_importances_use_impurity_decrease_and_sum_to_one() -> None:
    # Feature 0 separates {1, 3} from {10, 14}; the right pair has the same
    # value of feature 0, so only feature 1 can split it.
    X = [[0.0, 5.0], [1.0, 6.0], [2.0, 0.0], [2.0, 9.0]]
    model = DecisionTreeRegressor().fit(X, [1.0, 3.0, 10.0, 14.0])

    # Decreases: the root brings 110 - 2 - 8 = 100 on feature 0; the left pair
    # (SSE 2) splits on feature 0 (feature 1 ties and loses); the right pair
    # (SSE 8) splits on feature 1. Feature 0: 102, feature 1: 8, total 110.
    importances = model.feature_importances_
    assert importances.tolist() == pytest.approx([102 / 110, 8 / 110])


def test_xor_data_is_learned_through_a_split_that_gains_nothing() -> None:
    X = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
    y = [0, 1, 1, 0]

    model = DecisionTreeClassifier().fit(X, y)

    # Every first split leaves one sample of each class on both sides, so it
    # does not decrease the impurity; like scikit-learn, the tree splits anyway
    # (on the lowest feature index, by the tie-breaking rule) and each child
    # then splits on feature 1 into pure leaves. Only those two splits gain:
    # 2 * 0.5 each, all on feature 1.
    assert model.tree_.feature[0] == 0
    assert model.get_n_leaves() == 4
    assert model.get_depth() == 2
    assert model.predict(X).tolist() == y
    assert model.feature_importances_.tolist() == [0.0, 1.0]
    reference = SklearnDecisionTreeClassifier(random_state=0).fit(X, y)
    assert model.get_n_leaves() == reference.get_n_leaves()
    assert model.predict(X).tolist() == reference.predict(X).tolist()


def test_regressor_learns_xor_targets_through_a_split_that_gains_nothing() -> None:
    X = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
    y = [0.0, 1.0, 1.0, 0.0]

    model = DecisionTreeRegressor().fit(X, y)

    assert model.get_n_leaves() == 4
    assert model.predict(X).tolist() == y


def test_best_split_gain_that_rounds_below_zero_is_clipped_to_zero() -> None:
    # Both sides hold the classes in the parent's proportions (1:5), so the
    # split gains exactly nothing. In floating point the children's costs
    # (5/3 + 10/3) add up to about 9e-16 more than the parent's 5.0, and a
    # negative gain would make a feature importance negative.
    X = np.array([[0.0]] * 6 + [[1.0]] * 12)
    T = np.eye(2)[[0, 1, 1, 1, 1, 1] * 3]
    parent_cost = float(
        _weighted_impurity(T.sum(axis=0)[None, :], np.array([18.0]), "gini")[0]
    )

    split = _best_split(X, T, "gini", 1, parent_cost)

    assert split == (0, 0.5, 0.0)


def test_ties_between_features_are_broken_by_lowest_feature_index() -> None:
    # Both columns offer the same split.
    X = [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]]

    model = DecisionTreeClassifier().fit(X, [0, 0, 1, 1])

    assert model.tree_.feature[0] == 0


def test_tie_tolerance_scales_with_the_node_impurity() -> None:
    # Feature 1 mirrors feature 0, so both give the same partition, but the
    # cumulative sums run in opposite orders and round differently. With targets
    # around 1e6 that noise is far above any fixed tolerance, so only a
    # tolerance proportional to the node's impurity keeps the documented
    # tie-break (lowest feature index). This seed is one where the noise alone
    # would pick feature 1.
    rng = np.random.default_rng(15)
    x = rng.permutation(8).astype(np.float64)
    X = np.column_stack([x, -x])
    y = rng.normal(size=8) * 1e3 + 1e6

    model = DecisionTreeRegressor(max_depth=1).fit(X, y)

    assert model.tree_.feature[0] == 0


def test_feature_importances_are_normalized_when_the_total_decrease_is_below_one() -> (
    None
):
    # The only split decreases the squared error by 2 * 0.05**2 = 0.005.
    model = DecisionTreeRegressor().fit([[1.0], [2.0]], [0.0, 0.1])

    assert model.feature_importances_.tolist() == [1.0]


def test_ties_between_thresholds_are_broken_by_lowest_threshold() -> None:
    # Cutting after the first or after the last sample is equally good.
    X = [[1.0], [2.0], [3.0], [4.0]]

    model = DecisionTreeClassifier(max_depth=1).fit(X, [0, 1, 1, 0])

    assert model.tree_.threshold[0] == 1.5


@pytest.mark.parametrize("seed", range(10))
def test_mathematically_equal_gains_are_tied_despite_rounding_noise(seed: int) -> None:
    rng = np.random.default_rng(seed)
    x = np.arange(20.0)
    # The second column lists the samples in reverse order: it offers exactly
    # the same partitions, with the left and right sides swapped. Floating point
    # sums differ in the last bits, which must not decide between the columns.
    X = np.column_stack([x, x[::-1]])
    y = rng.normal(size=20)

    model = DecisionTreeRegressor(max_depth=1).fit(X, y)

    assert model.tree_.feature[0] == 0


def test_regressor_is_invariant_to_a_constant_shift_of_the_targets() -> None:
    X, y, queries = _random_data(100, 3)

    plain = DecisionTreeRegressor(max_depth=4).fit(X, y)
    shifted = DecisionTreeRegressor(max_depth=4).fit(X, y + 1e8)

    # Without centring, sums of squares near 1e16 would swamp the spread of y.
    np.testing.assert_array_equal(plain.tree_.feature, shifted.tree_.feature)
    np.testing.assert_allclose(plain.tree_.threshold, shifted.tree_.threshold)
    # rtol/atol 1e-6: y + 1e8 has only about 1e-8 absolute resolution.
    np.testing.assert_allclose(
        plain.predict(queries), shifted.predict(queries) - 1e8, rtol=1e-6, atol=1e-6
    )


def test_regressor_with_nearly_constant_targets_is_a_single_leaf() -> None:
    X = np.arange(6.0)[:, None]

    model = DecisionTreeRegressor().fit(X, np.full(6, 0.1))

    assert model.get_n_leaves() == 1
    np.testing.assert_allclose(model.predict([[3.0]]), [0.1], rtol=1e-12)


def test_classifier_predict_proba_of_an_impure_leaf_is_class_fractions() -> None:
    # The three samples at x=1 cannot be separated: labels a, a, b.
    model = DecisionTreeClassifier().fit(
        [[1.0], [1.0], [1.0], [5.0]], ["a", "a", "b", "b"]
    )

    np.testing.assert_allclose(
        model.predict_proba([[1.0], [5.0]]), [[2 / 3, 1 / 3], [0.0, 1.0]]
    )
    assert model.predict([[1.0], [5.0]]).tolist() == ["a", "b"]


def test_classifier_leaf_tie_between_classes_goes_to_the_first_class() -> None:
    model = DecisionTreeClassifier().fit([[1.0], [1.0]], ["b", "a"])

    assert model.classes_.tolist() == ["a", "b"]
    assert model.predict([[1.0]]).tolist() == ["a"]


def test_classifier_predict_proba_columns_follow_classes_order() -> None:
    model = DecisionTreeClassifier().fit([[1.0], [2.0], [3.0]], ["z", "m", "a"])

    assert model.classes_.tolist() == ["a", "m", "z"]
    # Samples 3, 2, 1 have labels "a", "m", "z": the columns in order.
    np.testing.assert_array_equal(model.predict_proba([[3.0], [2.0], [1.0]]), np.eye(3))


def test_max_depth_one_gives_a_stump() -> None:
    X = np.arange(8.0)[:, None]

    model = DecisionTreeClassifier(max_depth=1).fit(X, [0, 1, 0, 1, 0, 1, 0, 1])

    assert model.get_depth() == 1
    assert model.get_n_leaves() == 2


def test_min_samples_split_stops_splitting_small_nodes() -> None:
    X = np.arange(6.0)[:, None]
    y = [0, 0, 0, 1, 1, 1]

    exact = DecisionTreeClassifier(min_samples_split=6).fit(X, y)
    too_big = DecisionTreeClassifier(min_samples_split=7).fit(X, y)

    # The root has 6 samples: it splits when the limit is 6 but not when it is 7.
    assert exact.get_n_leaves() == 2
    assert too_big.get_n_leaves() == 1


def test_min_samples_leaf_larger_than_half_the_data_gives_a_single_leaf() -> None:
    model = DecisionTreeClassifier(min_samples_leaf=3).fit(
        [[1.0], [2.0], [3.0], [4.0]], [0, 0, 1, 1]
    )

    assert model.get_n_leaves() == 1


def test_apply_returns_leaf_indices_of_the_tree() -> None:
    model = DecisionTreeClassifier().fit(
        [[1.0], [2.0], [3.0], [10.0], [11.0], [12.0]], [0, 0, 0, 1, 1, 1]
    )

    # Preorder numbering: root 0, left leaf 1, right leaf 2.
    assert model.apply([[0.0], [20.0], [6.5], [7.0]]).tolist() == [1, 2, 1, 2]


def test_tree_apply_walks_a_handmade_tree_of_depth_two() -> None:
    # Root splits x0 <= 0; its left child splits x1 <= 0; node numbering is
    # preorder: 0 root, 1 left internal, 2 and 3 its leaves, 4 right leaf.
    tree = Tree(
        children_left=np.array([1, 2, -1, -1, -1]),
        children_right=np.array([4, 3, -1, -1, -1]),
        feature=np.array([0, 1, -1, -1, -1]),
        threshold=np.array([0.0, 0.0, np.nan, np.nan, np.nan]),
        value=np.zeros((5, 1)),
        impurity=np.zeros(5),
        n_node_samples=np.ones(5, dtype=np.intp),
        max_depth=2,
    )

    leaves = tree.apply(np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]]))

    assert leaves.tolist() == [2, 3, 4, 4]


# --- Reference: scikit-learn --------------------------------------------------

# Fully grown trees are left out on purpose: their small nodes often contain
# exact ties (for example two features that both isolate the same extreme
# sample), which scikit-learn breaks at random and this library by lowest
# feature index. The settings below keep every node large enough to avoid them.
TREE_PARAMS = [
    {"max_depth": 1},
    {"max_depth": 2},
    {"min_samples_split": 40},
    {"min_samples_leaf": 25},
    {"max_depth": 3, "min_samples_split": 50, "min_samples_leaf": 12},
]
TREE_PARAM_IDS = ["depth-1", "depth-2", "split-40", "leaf-25", "combined"]


def _assert_same_structure(tree: Tree, sk_tree: Any) -> None:
    np.testing.assert_array_equal(tree.children_left, sk_tree.children_left)
    np.testing.assert_array_equal(tree.children_right, sk_tree.children_right)
    np.testing.assert_array_equal(tree.n_node_samples, sk_tree.n_node_samples)
    internal = sk_tree.children_left != -1
    np.testing.assert_array_equal(tree.feature[internal], sk_tree.feature[internal])
    np.testing.assert_allclose(
        tree.threshold[internal], sk_tree.threshold[internal], rtol=1e-12
    )
    # Leaves use -1 and nan here (scikit-learn: -2 and -2.0).
    assert np.all(tree.feature[~internal] == -1)
    assert np.all(np.isnan(tree.threshold[~internal]))
    np.testing.assert_allclose(tree.impurity, sk_tree.impurity, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("criterion", ["gini", "entropy"])
@pytest.mark.parametrize("params", TREE_PARAMS, ids=TREE_PARAM_IDS)
def test_classifier_matches_scikit_learn(
    params: dict[str, Any], criterion: str
) -> None:
    X, _, queries = _random_data()
    y = _three_class_labels(X)

    ours = DecisionTreeClassifier(criterion=criterion, **params).fit(X, y)
    theirs = SklearnDecisionTreeClassifier(
        criterion=criterion, random_state=0, **params
    ).fit(X, y)

    _assert_same_structure(ours.tree_, theirs.tree_)
    # scikit-learn stores class fractions in value; ours are counts.
    sk_value = theirs.tree_.value[:, 0, :]
    np.testing.assert_allclose(
        ours.tree_.value / ours.tree_.value.sum(axis=1, keepdims=True),
        sk_value / sk_value.sum(axis=1, keepdims=True),
        rtol=1e-12,
    )
    assert ours.classes_.tolist() == theirs.classes_.tolist()
    assert ours.n_classes_ == 3
    assert ours.get_depth() == theirs.get_depth()
    assert ours.get_n_leaves() == theirs.get_n_leaves()
    np.testing.assert_allclose(
        ours.feature_importances_, theirs.feature_importances_, rtol=1e-7, atol=1e-12
    )
    for data in (X, queries):
        np.testing.assert_array_equal(ours.apply(data), theirs.apply(data))
        np.testing.assert_array_equal(ours.predict(data), theirs.predict(data))
        np.testing.assert_allclose(
            ours.predict_proba(data), theirs.predict_proba(data), rtol=1e-12
        )


@pytest.mark.parametrize("params", TREE_PARAMS, ids=TREE_PARAM_IDS)
def test_regressor_matches_scikit_learn(params: dict[str, Any]) -> None:
    X, y, queries = _random_data()

    ours = DecisionTreeRegressor(**params).fit(X, y)
    theirs = SklearnDecisionTreeRegressor(random_state=0, **params).fit(X, y)

    _assert_same_structure(ours.tree_, theirs.tree_)
    np.testing.assert_allclose(
        ours.tree_.value[:, 0], theirs.tree_.value[:, 0, 0], rtol=1e-9, atol=1e-12
    )
    assert ours.get_depth() == theirs.get_depth()
    assert ours.get_n_leaves() == theirs.get_n_leaves()
    np.testing.assert_allclose(
        ours.feature_importances_, theirs.feature_importances_, rtol=1e-7, atol=1e-10
    )
    for data in (X, queries):
        np.testing.assert_array_equal(ours.apply(data), theirs.apply(data))
        np.testing.assert_allclose(
            ours.predict(data), theirs.predict(data), rtol=1e-9, atol=1e-12
        )


def test_classifier_matches_scikit_learn_on_a_single_feature() -> None:
    X, _, _ = _random_data(200, 1)
    y = _three_class_labels(X)

    ours = DecisionTreeClassifier().fit(X, y)
    theirs = SklearnDecisionTreeClassifier(random_state=0).fit(X, y)

    _assert_same_structure(ours.tree_, theirs.tree_)
    np.testing.assert_array_equal(ours.predict(X), theirs.predict(X))


# --- Properties -------------------------------------------------------------

seeds = st.integers(min_value=0, max_value=100_000)


def _hypothesis_data(
    seed: int, n_samples: int
) -> tuple[FloatArray, NDArray[np.intp], FloatArray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_samples, 3))
    labels = rng.integers(0, 3, size=n_samples)
    return X, labels, rng.normal(size=n_samples)


@settings(max_examples=40)
@given(seed=seeds, n_samples=st.integers(2, 60))
def test_classifier_without_limits_fits_distinct_points_perfectly(
    seed: int, n_samples: int
) -> None:
    X, labels, _ = _hypothesis_data(seed, n_samples)

    model = DecisionTreeClassifier().fit(X, labels)

    assert model.score(X, labels) == 1.0


@settings(max_examples=40)
@given(seed=seeds, n_samples=st.integers(2, 60))
def test_regressor_without_limits_interpolates_distinct_points(
    seed: int, n_samples: int
) -> None:
    X, _, y = _hypothesis_data(seed, n_samples)

    model = DecisionTreeRegressor().fit(X, y)

    np.testing.assert_allclose(model.predict(X), y, atol=1e-12)


@settings(max_examples=40)
@given(
    seed=seeds,
    min_samples_leaf=st.integers(1, 8),
    max_depth=st.one_of(st.none(), st.integers(1, 5)),
)
def test_leaves_respect_min_samples_leaf_and_depth_respects_max_depth(
    seed: int, min_samples_leaf: int, max_depth: int | None
) -> None:
    X, labels, y = _hypothesis_data(seed, 50)

    classifier = DecisionTreeClassifier(
        min_samples_leaf=min_samples_leaf, max_depth=max_depth
    ).fit(X, labels)
    regressor = DecisionTreeRegressor(
        min_samples_leaf=min_samples_leaf, max_depth=max_depth
    ).fit(X, y)

    for model in (classifier, regressor):
        is_leaf = model.tree_.children_left == -1
        assert model.tree_.n_node_samples[is_leaf].min() >= min_samples_leaf
        assert model.tree_.n_node_samples[is_leaf].sum() == 50
        assert max_depth is None or model.get_depth() <= max_depth


@settings(max_examples=40)
@given(seed=seeds, n_samples=st.integers(1, 60))
def test_predict_proba_rows_sum_to_one(seed: int, n_samples: int) -> None:
    X, labels, _ = _hypothesis_data(seed, n_samples)

    proba = DecisionTreeClassifier(max_depth=3).fit(X, labels).predict_proba(X)

    np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-12)


@settings(max_examples=40)
@given(seed=seeds)
def test_classifier_predictions_are_invariant_to_the_order_of_training_rows(
    seed: int,
) -> None:
    X, labels, _ = _hypothesis_data(seed, 40)
    order = np.random.default_rng(seed + 1).permutation(40)
    queries = np.random.default_rng(seed + 2).normal(size=(20, 3))

    original = DecisionTreeClassifier(max_depth=4).fit(X, labels)
    shuffled = DecisionTreeClassifier(max_depth=4).fit(X[order], labels[order])

    np.testing.assert_allclose(
        original.predict_proba(queries), shuffled.predict_proba(queries), rtol=1e-9
    )


@settings(max_examples=40)
@given(seed=seeds)
def test_regressor_predictions_are_invariant_to_the_order_of_training_rows(
    seed: int,
) -> None:
    X, _, y = _hypothesis_data(seed, 40)
    order = np.random.default_rng(seed + 1).permutation(40)
    queries = np.random.default_rng(seed + 2).normal(size=(20, 3))

    original = DecisionTreeRegressor(max_depth=4).fit(X, y)
    shuffled = DecisionTreeRegressor(max_depth=4).fit(X[order], y[order])

    np.testing.assert_allclose(
        original.predict(queries), shuffled.predict(queries), rtol=1e-9, atol=1e-12
    )


def test_feature_importances_of_a_fitted_tree_are_nonnegative_and_sum_to_one() -> None:
    X, y, _ = _random_data()

    importances = DecisionTreeRegressor(max_depth=5).fit(X, y).feature_importances_

    assert importances.sum() == pytest.approx(1.0, rel=1e-12)
    assert np.all(importances >= 0)


# --- Edge cases -------------------------------------------------------------


@pytest.mark.parametrize(
    ("estimator_class", "y", "expected"),
    [(DecisionTreeClassifier, ["cat"], "cat"), (DecisionTreeRegressor, [4.5], 4.5)],
    ids=ESTIMATOR_IDS,
)
def test_single_sample_gives_a_single_leaf(
    estimator_class: type[Estimator], y: list[Any], expected: Any
) -> None:
    model = estimator_class().fit([[1.0, 2.0]], y)

    assert model.get_n_leaves() == 1
    assert model.get_depth() == 0
    assert model.predict([[100.0, -5.0]]).tolist() == [expected]
    assert model.feature_importances_.tolist() == [0.0, 0.0]
    assert model.apply([[0.0, 0.0]]).tolist() == [0]


def test_constant_features_give_a_single_leaf_predicting_the_majority() -> None:
    X = np.ones((5, 2))

    model = DecisionTreeClassifier().fit(X, [1, 1, 0, 1, 0])

    assert model.get_n_leaves() == 1
    assert model.predict(X).tolist() == [1] * 5
    np.testing.assert_allclose(model.predict_proba(X[:1]), [[0.4, 0.6]])


def test_constant_feature_is_ignored_when_another_feature_is_informative() -> None:
    X = [[7.0, 1.0], [7.0, 2.0], [7.0, 3.0], [7.0, 4.0]]

    model = DecisionTreeClassifier().fit(X, [0, 0, 1, 1])

    assert model.tree_.feature[0] == 1
    assert model.feature_importances_.tolist() == [0.0, 1.0]


def test_all_labels_equal_gives_a_single_leaf_with_probability_one() -> None:
    model = DecisionTreeClassifier().fit([[1.0], [2.0], [3.0]], ["x", "x", "x"])

    assert model.classes_.tolist() == ["x"]
    assert model.get_n_leaves() == 1
    assert model.predict_proba([[5.0]]).tolist() == [[1.0]]
    assert model.feature_importances_.tolist() == [0.0]


def test_all_targets_equal_gives_a_single_leaf() -> None:
    model = DecisionTreeRegressor().fit([[1.0], [2.0], [3.0]], [2.0, 2.0, 2.0])

    assert model.get_n_leaves() == 1
    assert model.predict([[9.0]]).tolist() == [2.0]


def test_duplicated_points_with_conflicting_labels_stay_in_one_leaf() -> None:
    X = [[1.0], [1.0], [1.0], [5.0]]

    model = DecisionTreeClassifier().fit(X, [0, 0, 1, 1])

    # The three samples at x=1 cannot be told apart, so the tree stops after
    # separating them from x=5 and the majority label 0 wins their leaf.
    assert model.get_n_leaves() == 2
    assert model.get_depth() == 1
    assert model.score(X, [0, 0, 1, 1]) == 0.75


def test_integer_and_boolean_labels_are_supported() -> None:
    X = [[0.0], [1.0], [2.0], [3.0]]

    ints = DecisionTreeClassifier().fit(X, [3, 3, 7, 7])
    bools = DecisionTreeClassifier().fit(X, [False, False, True, True])

    assert ints.predict([[0.0], [3.0]]).tolist() == [3, 7]
    assert bools.predict([[0.0], [3.0]]).tolist() == [False, True]


def test_numpy_integers_are_valid_hyperparameters() -> None:
    params: dict[str, Any] = {
        "max_depth": np.int64(2),
        "min_samples_split": np.int32(2),
        "min_samples_leaf": np.int8(1),
    }
    model = DecisionTreeClassifier(**params)

    model.fit([[0.0], [1.0], [2.0], [3.0]], [0, 1, 0, 1])

    assert model.get_depth() == 2


def test_refitting_replaces_the_previous_tree() -> None:
    model = DecisionTreeClassifier()
    model.fit([[0.0], [1.0]], [0, 1])

    model.fit([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]], ["a", "b", "b"])

    assert model.n_features_in_ == 2
    assert model.classes_.tolist() == ["a", "b"]


# --- Errors -----------------------------------------------------------------


@pytest.mark.parametrize("estimator_class", ESTIMATORS, ids=ESTIMATOR_IDS)
@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"max_depth": 0}, "max_depth must be None or an integer >= 1, got 0."),
        ({"max_depth": -3}, "max_depth must be None or an integer >= 1, got -3."),
        ({"max_depth": 2.0}, "max_depth must be None or an integer >= 1, got 2.0."),
        ({"max_depth": True}, "max_depth must be None or an integer >= 1, got True."),
        ({"max_depth": "3"}, "max_depth must be None or an integer >= 1, got '3'."),
        (
            {"min_samples_split": 1},
            "min_samples_split must be an integer >= 2, got 1.",
        ),
        (
            {"min_samples_split": 0.5},
            "min_samples_split must be an integer >= 2, got 0.5.",
        ),
        (
            {"min_samples_split": True},
            "min_samples_split must be an integer >= 2, got True.",
        ),
        (
            {"min_samples_split": None},
            "min_samples_split must be an integer >= 2, got None.",
        ),
        ({"min_samples_leaf": 0}, "min_samples_leaf must be an integer >= 1, got 0."),
        (
            {"min_samples_leaf": 0.1},
            "min_samples_leaf must be an integer >= 1, got 0.1.",
        ),
        (
            {"min_samples_leaf": True},
            "min_samples_leaf must be an integer >= 1, got True.",
        ),
        (
            {"min_samples_leaf": None},
            "min_samples_leaf must be an integer >= 1, got None.",
        ),
    ],
    ids=[
        "depth-zero",
        "depth-negative",
        "depth-float",
        "depth-bool",
        "depth-str",
        "split-one",
        "split-float",
        "split-bool",
        "split-none",
        "leaf-zero",
        "leaf-float",
        "leaf-bool",
        "leaf-none",
    ],
)
def test_fit_with_invalid_hyperparameter_raises_value_error(
    estimator_class: type[Estimator], params: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=_exactly(message)):
        estimator_class(**params).fit([[0.0], [1.0]], [0, 1])


def test_classifier_with_invalid_criterion_raises_value_error() -> None:
    message = "criterion must be 'gini' or 'entropy', got 'log_loss'."

    with pytest.raises(ValueError, match=_exactly(message)):
        DecisionTreeClassifier(criterion="log_loss").fit([[0.0], [1.0]], [0, 1])


@pytest.mark.parametrize("criterion", ["absolute_error", "gini", None])
def test_regressor_with_invalid_criterion_raises_value_error(criterion: Any) -> None:
    message = f"criterion must be 'squared_error', got {criterion!r}."

    with pytest.raises(ValueError, match=_exactly(message)):
        DecisionTreeRegressor(criterion=criterion).fit([[0.0], [1.0]], [0.0, 1.0])


@pytest.mark.parametrize("estimator_class", ESTIMATORS, ids=ESTIMATOR_IDS)
def test_methods_before_fit_raise_not_fitted_error(
    estimator_class: type[Estimator],
) -> None:
    model = estimator_class()

    with pytest.raises(NotFittedError):
        model.predict([[0.0]])
    with pytest.raises(NotFittedError):
        model.apply([[0.0]])
    with pytest.raises(NotFittedError):
        model.get_depth()
    with pytest.raises(NotFittedError):
        model.get_n_leaves()


def test_classifier_predict_proba_before_fit_raises_not_fitted_error() -> None:
    with pytest.raises(NotFittedError):
        DecisionTreeClassifier().predict_proba([[0.0]])


@pytest.mark.parametrize("method", ["predict", "apply", "predict_proba"])
def test_methods_with_wrong_number_of_features_raise_value_error(method: str) -> None:
    model = DecisionTreeClassifier().fit([[0.0, 1.0], [1.0, 0.0]], [0, 1])
    message = "X has 3 features, but the estimator was fitted with 2 features."

    with pytest.raises(ValueError, match=_exactly(message)):
        getattr(model, method)(np.zeros((1, 3)))


def test_fit_with_inconsistent_sample_counts_raises_value_error() -> None:
    with pytest.raises(ValueError, match="inconsistent numbers of samples"):
        DecisionTreeClassifier().fit([[0.0], [1.0]], [0, 1, 1])


def test_classifier_fit_with_nan_labels_raises_value_error() -> None:
    message = "y contains NaN or infinite values."

    with pytest.raises(ValueError, match=_exactly(message)):
        DecisionTreeClassifier().fit([[0.0], [1.0]], [0.0, np.nan])
