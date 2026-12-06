"""Tests for mlfs.neighbors.KNeighborsClassifier and KNeighborsRegressor."""

from typing import Any

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from sklearn.neighbors import KNeighborsClassifier as SklearnKNeighborsClassifier
from sklearn.neighbors import KNeighborsRegressor as SklearnKNeighborsRegressor

from mlfs._typing import FloatArray, NDArray
from mlfs.exceptions import NotFittedError
from mlfs.neighbors import KNeighborsClassifier, KNeighborsRegressor
from mlfs.neighbors._common import _k_smallest, _neighbor_weights
from mlfs.utils.estimator_checks import check_estimator

ESTIMATORS = [KNeighborsClassifier, KNeighborsRegressor]
ESTIMATOR_IDS = ["classifier", "regressor"]


def _random_data(
    n_samples: int = 80, n_features: int = 4
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Continuous data (no distance ties with probability 1) and queries."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n_samples, n_features))
    y = X[:, 0] - 2 * X[:, 1] + 0.1 * rng.normal(size=n_samples)
    queries = rng.normal(size=(25, n_features))
    return X, y, queries


def _three_class_labels(X: FloatArray) -> NDArray[Any]:
    """Three string classes ("ant" < "bee" < "cat") that depend on X."""
    index = (X[:, 0] > 0).astype(int) + (X[:, 1] > 0.5).astype(int)
    labels: NDArray[Any] = np.array(["ant", "bee", "cat"])[index]
    return labels


# --- Contract ---------------------------------------------------------------


@pytest.mark.parametrize("estimator_class", ESTIMATORS, ids=ESTIMATOR_IDS)
@pytest.mark.parametrize(
    "params",
    [{}, {"weights": "distance"}, {"p": 1}, {"p": 3.5}, {"n_neighbors": 1}],
    ids=["defaults", "distance-weights", "manhattan", "p-3.5", "one-neighbor"],
)
def test_knn_satisfies_estimator_contract(
    estimator_class: type[KNeighborsClassifier] | type[KNeighborsRegressor],
    params: dict[str, Any],
) -> None:
    check_estimator(estimator_class(**params))


@pytest.mark.parametrize("estimator_class", ESTIMATORS, ids=ESTIMATOR_IDS)
def test_knn_default_hyperparameters_match_scikit_learn(
    estimator_class: type[KNeighborsClassifier] | type[KNeighborsRegressor],
) -> None:
    # These defaults are public API, and the same as scikit-learn's.
    assert estimator_class().get_params() == {
        "n_neighbors": 5,
        "weights": "uniform",
        "p": 2,
    }


# --- Known answers ----------------------------------------------------------


def test_classifier_with_one_neighbor_returns_label_of_nearest_sample() -> None:
    model = KNeighborsClassifier(n_neighbors=1).fit([[0.0], [10.0]], ["left", "right"])

    # 3 is closer to 0 (distance 3) than to 10 (distance 7); 6 is closer to 10.
    assert model.predict([[3.0], [6.0]]).tolist() == ["left", "right"]


def test_classifier_uniform_proba_is_share_of_neighbor_votes() -> None:
    model = KNeighborsClassifier(n_neighbors=3).fit(
        [[0.0], [1.0], [2.0], [3.0]], [0, 0, 1, 1]
    )

    proba = model.predict_proba([[1.2]])

    # Neighbors of 1.2: 1.0, 2.0, 0.0 with labels 0, 1, 0: votes 2 to 1.
    np.testing.assert_allclose(proba, [[2 / 3, 1 / 3]])


def test_classifier_distance_proba_is_share_of_inverse_distances() -> None:
    model = KNeighborsClassifier(n_neighbors=3, weights="distance").fit(
        [[0.0], [1.0], [2.0], [3.0]], [0, 0, 1, 1]
    )

    proba = model.predict_proba([[1.2]])

    # Distances 0.2, 0.8, 1.2 give weights 5, 5/4, 5/6, of labels 0, 1, 0.
    # Class 0 gets 5 + 5/6 = 70/12 out of 85/12 in total: 14/17; class 1 gets 3/17.
    np.testing.assert_allclose(proba, [[14 / 17, 3 / 17]])


def test_classifier_distance_weights_can_overturn_the_majority() -> None:
    X = [[0.0], [2.0], [3.0]]
    y = [0, 0, 1]
    query = [[2.9]]

    uniform = KNeighborsClassifier(n_neighbors=3).fit(X, y).predict(query)
    distance = (
        KNeighborsClassifier(n_neighbors=3, weights="distance").fit(X, y).predict(query)
    )

    # Two of three neighbors have label 0, but the label-1 sample is at
    # distance 0.1 (weight 10) while the others weigh 1/2.9 and 1/0.9.
    assert uniform.tolist() == [0]
    assert distance.tolist() == [1]


def test_classifier_vote_tie_goes_to_the_first_class_in_classes() -> None:
    # The nearest sample (by index) has label "b", but "a" sorts first.
    model = KNeighborsClassifier(n_neighbors=2).fit([[0.0], [2.0]], ["b", "a"])

    assert model.predict([[1.0]]).tolist() == ["a"]


def test_regressor_uniform_prediction_is_mean_of_neighbor_targets() -> None:
    model = KNeighborsRegressor(n_neighbors=2).fit(
        [[0.0], [1.0], [2.0], [3.0]], [0.0, 1.0, 4.0, 9.0]
    )

    # Neighbors of 1.4: 1.0 and 2.0 with targets 1 and 4.
    np.testing.assert_allclose(model.predict([[1.4]]), [2.5])


def test_regressor_distance_prediction_is_inverse_distance_weighted_mean() -> None:
    model = KNeighborsRegressor(n_neighbors=2, weights="distance").fit(
        [[0.0], [1.0], [2.0], [3.0]], [0.0, 1.0, 4.0, 9.0]
    )

    # Weights 1/0.4 = 5/2 and 1/0.6 = 5/3: (5/2 * 1 + 5/3 * 4) / (25/6) = 11/5.
    np.testing.assert_allclose(model.predict([[1.4]]), [2.2])


@pytest.mark.parametrize(
    ("p", "expected"),
    [(1, 10.0), (2, 20.0)],
    ids=["manhattan", "euclidean"],
)
def test_regressor_p_selects_the_distance_used_to_find_the_neighbor(
    p: float, expected: float
) -> None:
    # From the origin, (3, 0) is at L1 distance 3 and L2 distance 3, while
    # (2, 2) is at L1 distance 4 and L2 distance sqrt(8) ~ 2.83.
    model = KNeighborsRegressor(n_neighbors=1, p=p).fit(
        [[3.0, 0.0], [2.0, 2.0]], [10.0, 20.0]
    )

    np.testing.assert_allclose(model.predict([[0.0, 0.0]]), [expected])


@pytest.mark.parametrize(
    ("p", "expected"),
    [(1, 7.0), (2, 5.0)],
    ids=["manhattan", "euclidean"],
)
def test_kneighbors_distance_to_a_3_4_5_triangle_vertex(
    p: float, expected: float
) -> None:
    model = KNeighborsRegressor(n_neighbors=1, p=p).fit([[3.0, 4.0]], [0.0])

    distances, indices = model.kneighbors([[0.0, 0.0]])

    np.testing.assert_allclose(distances, [[expected]])
    assert indices.tolist() == [[0]]


def test_kneighbors_returns_neighbors_sorted_by_increasing_distance() -> None:
    model = KNeighborsRegressor(n_neighbors=3).fit(
        [[5.0], [0.0], [2.0], [9.0]], [0] * 4
    )

    distances, indices = model.kneighbors([[1.0]])

    # Distances from 1: 4, 1, 1, 8 -> 0.0 and 2.0 tie, then 5.0.
    np.testing.assert_allclose(distances, [[1.0, 1.0, 4.0]])
    assert indices.tolist() == [[1, 2, 0]]


def test_kneighbors_equal_distances_are_ordered_by_increasing_index() -> None:
    model = KNeighborsRegressor(n_neighbors=3).fit(
        [[1.0], [-1.0], [1.0], [-1.0]], [0] * 4
    )

    _, indices = model.kneighbors([[0.0]])

    # All four samples are at distance 1; the three lowest indices are kept.
    assert indices.tolist() == [[0, 1, 2]]


def test_kneighbors_tie_at_the_cutoff_keeps_the_lowest_indices() -> None:
    model = KNeighborsRegressor(n_neighbors=2).fit(
        [[2.0], [1.0], [-1.0], [1.0]], [0] * 4
    )

    distances, indices = model.kneighbors([[0.0]])

    # Distances are 2, 1, 1, 1: one tied sample must be dropped, the last one.
    np.testing.assert_allclose(distances, [[1.0, 1.0]])
    assert indices.tolist() == [[1, 2]]


# --- Reference: scikit-learn ------------------------------------------------

# The data is continuous, so no two distances tie and every result is uniquely
# defined. Distances are computed in two different ways, hence the tolerance
# of 1e-10 (a few ulps of rounding error) instead of exact equality.
SKLEARN_PARAMS = [
    pytest.param(k, weights, p, id=f"k{k}-{weights}-p{p}")
    for k in (1, 5, 7)
    for weights in ("uniform", "distance")
    for p in (1, 2, 3.5)
]


@pytest.mark.parametrize(("k", "weights", "p"), SKLEARN_PARAMS)
def test_classifier_matches_scikit_learn_with_three_string_classes(
    k: int, weights: str, p: float
) -> None:
    X, _, queries = _random_data()
    y = _three_class_labels(X)

    ours = KNeighborsClassifier(n_neighbors=k, weights=weights, p=p).fit(X, y)
    theirs = SklearnKNeighborsClassifier(
        n_neighbors=k, weights=weights, p=p, algorithm="brute"
    ).fit(X, y)

    np.testing.assert_array_equal(ours.classes_, theirs.classes_)
    np.testing.assert_array_equal(ours.predict(queries), theirs.predict(queries))
    np.testing.assert_allclose(
        ours.predict_proba(queries), theirs.predict_proba(queries), atol=1e-10
    )


@pytest.mark.parametrize(("k", "weights", "p"), SKLEARN_PARAMS)
def test_regressor_matches_scikit_learn(k: int, weights: str, p: float) -> None:
    X, y, queries = _random_data()

    ours = KNeighborsRegressor(n_neighbors=k, weights=weights, p=p).fit(X, y)
    theirs = SklearnKNeighborsRegressor(
        n_neighbors=k, weights=weights, p=p, algorithm="brute"
    ).fit(X, y)

    np.testing.assert_allclose(ours.predict(queries), theirs.predict(queries))


@pytest.mark.parametrize("p", [1, 2, 3.5])
def test_kneighbors_matches_scikit_learn(p: float) -> None:
    X, y, queries = _random_data()

    ours = KNeighborsRegressor(n_neighbors=6, p=p).fit(X, y)
    theirs = SklearnKNeighborsRegressor(n_neighbors=6, p=p, algorithm="brute").fit(X, y)
    our_distances, our_indices = ours.kneighbors(queries)
    their_distances, their_indices = theirs.kneighbors(queries)

    np.testing.assert_allclose(our_distances, their_distances, atol=1e-10)
    np.testing.assert_array_equal(our_indices, their_indices)


def test_kneighbors_without_query_matches_scikit_learn_leave_one_out() -> None:
    X, y, _ = _random_data()

    ours = KNeighborsRegressor(n_neighbors=4).fit(X, y)
    theirs = SklearnKNeighborsRegressor(n_neighbors=4, algorithm="brute").fit(X, y)
    our_distances, our_indices = ours.kneighbors()
    their_distances, their_indices = theirs.kneighbors()

    np.testing.assert_allclose(our_distances, their_distances, atol=1e-10)
    np.testing.assert_array_equal(our_indices, their_indices)


@pytest.mark.parametrize("k", [1, 2, 5, 17])
def test_kneighbors_on_a_large_training_set_matches_a_full_sort(k: int) -> None:
    # NumPy's partition sorts short rows completely, so on small training sets
    # a partition around the wrong position still reads the right k-th
    # distance. A few hundred points take the real selection algorithm, where
    # only the exact position is guaranteed.
    X, y, queries = _random_data(n_samples=300)

    ours = KNeighborsRegressor(n_neighbors=k).fit(X, y)
    theirs = SklearnKNeighborsRegressor(n_neighbors=k, algorithm="brute").fit(X, y)
    our_distances, our_indices = ours.kneighbors(queries)

    all_distances = np.linalg.norm(queries[:, None, :] - X[None, :, :], axis=2)
    expected_indices = np.argsort(all_distances, axis=1, kind="stable")[:, :k]
    np.testing.assert_array_equal(our_indices, expected_indices)
    np.testing.assert_allclose(
        our_distances,
        np.take_along_axis(all_distances, expected_indices, axis=1),
        atol=1e-10,
    )
    np.testing.assert_array_equal(our_indices, theirs.kneighbors(queries)[1])


# --- Properties -------------------------------------------------------------

# Small integers make many distances tie, which stresses the tie-breaking rule.
_small_ints = st.integers(-3, 3).map(float)


@st.composite
def _integer_problems(draw: st.DrawFn) -> tuple[FloatArray, FloatArray, int]:
    n_features = draw(st.integers(1, 3))
    n_train = draw(st.integers(1, 12))
    X = draw(hnp.arrays(np.float64, (n_train, n_features), elements=_small_ints))
    queries = draw(
        hnp.arrays(
            np.float64, (draw(st.integers(1, 6)), n_features), elements=_small_ints
        )
    )
    return X, queries, draw(st.integers(1, n_train))


@given(problem=_integer_problems(), p=st.sampled_from([1, 2]))
def test_kneighbors_equals_stable_argsort_of_independent_distances(
    problem: tuple[FloatArray, FloatArray, int], p: int
) -> None:
    X, queries, k = problem
    model = KNeighborsRegressor(n_neighbors=k, p=p).fit(X, np.zeros(len(X)))

    distances, indices = model.kneighbors(queries)

    # np.linalg.norm with a vector order is an independent implementation of
    # the Minkowski distance; a stable argsort breaks ties by lower index.
    expected = np.linalg.norm(queries[:, None, :] - X[None, :, :], ord=p, axis=2)
    expected_indices = np.argsort(expected, axis=1, kind="stable")[:, :k]
    np.testing.assert_array_equal(indices, expected_indices)
    np.testing.assert_allclose(
        distances, np.take_along_axis(expected, expected_indices, axis=1)
    )


@given(problem=_integer_problems(), weights=st.sampled_from(["uniform", "distance"]))
def test_classifier_proba_rows_are_distributions(
    problem: tuple[FloatArray, FloatArray, int], weights: str
) -> None:
    X, queries, k = problem
    y = np.arange(len(X)) % 3

    proba = (
        KNeighborsClassifier(n_neighbors=k, weights=weights)
        .fit(X, y)
        .predict_proba(queries)
    )

    assert np.all(proba >= 0)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)


@given(problem=_integer_problems(), weights=st.sampled_from(["uniform", "distance"]))
def test_regressor_prediction_stays_within_the_range_of_training_targets(
    problem: tuple[FloatArray, FloatArray, int], weights: str
) -> None:
    X, queries, k = problem
    y = np.arange(len(X), dtype=np.float64) ** 2

    pred = (
        KNeighborsRegressor(n_neighbors=k, weights=weights).fit(X, y).predict(queries)
    )

    # Weighted means of values lie in [min, max]; 1e-9 absorbs rounding.
    assert np.all(pred >= np.min(y) - 1e-9)
    assert np.all(pred <= np.max(y) + 1e-9)


# --- Edge cases -------------------------------------------------------------


def test_classifier_with_all_neighbors_gives_class_frequencies() -> None:
    model = KNeighborsClassifier(n_neighbors=4).fit(
        [[0.0], [1.0], [2.0], [3.0]], ["a", "b", "b", "b"]
    )

    np.testing.assert_allclose(model.predict_proba([[100.0]]), [[0.25, 0.75]])


def test_regressor_with_all_neighbors_predicts_the_mean_target() -> None:
    model = KNeighborsRegressor(n_neighbors=4).fit(
        [[0.0], [1.0], [2.0], [3.0]], [1.0, 2.0, 3.0, 6.0]
    )

    np.testing.assert_allclose(model.predict([[100.0], [-5.0]]), [3.0, 3.0])


def test_classifier_with_one_neighbor_reproduces_training_labels() -> None:
    X, _, _ = _random_data()
    y = _three_class_labels(X)

    predictions = KNeighborsClassifier(n_neighbors=1).fit(X, y).predict(X)

    np.testing.assert_array_equal(predictions, y)


def test_regressor_with_one_neighbor_reproduces_training_targets() -> None:
    X, y, _ = _random_data()

    predictions = KNeighborsRegressor(n_neighbors=1).fit(X, y).predict(X)

    np.testing.assert_array_equal(predictions, y)


def test_classifier_with_distance_weights_returns_exact_match_label() -> None:
    X = [[0.0], [1.0], [2.0]]
    model = KNeighborsClassifier(n_neighbors=3, weights="distance").fit(X, [0, 1, 1])

    proba = model.predict_proba([[0.0], [1.5]])

    # The first query sits on a sample, which takes all the weight; the second
    # does not, and keeps ordinary inverse-distance weights (0.5 / 0.5 / 1.5).
    np.testing.assert_allclose(proba[0], [1.0, 0.0])
    np.testing.assert_allclose(proba[1], [(1 / 1.5) / (1 / 1.5 + 4), 4 / (1 / 1.5 + 4)])


def test_classifier_with_duplicate_exact_matches_splits_weight_equally() -> None:
    X = [[1.0], [1.0], [1.0], [5.0]]
    model = KNeighborsClassifier(n_neighbors=4, weights="distance").fit(X, [0, 0, 1, 1])

    proba = model.predict_proba([[1.0]])

    # Only the three duplicates vote: two of class 0, one of class 1.
    np.testing.assert_allclose(proba, [[2 / 3, 1 / 3]])


def test_regressor_with_distance_weights_returns_exact_match_target() -> None:
    model = KNeighborsRegressor(n_neighbors=3, weights="distance").fit(
        [[0.0], [1.0], [2.0]], [7.0, 100.0, -50.0]
    )

    np.testing.assert_allclose(model.predict([[1.0]]), [100.0])


def test_neighbor_weights_for_distance_give_exact_matches_all_the_weight() -> None:
    distances = np.array([[0.0, 0.0, 1.0], [1.0, 2.0, 4.0]])

    weights = _neighbor_weights(distances, "distance")

    np.testing.assert_allclose(weights, [[1.0, 1.0, 0.0], [1.0, 0.5, 0.25]])


def test_k_smallest_with_k_equal_to_row_length_sorts_the_whole_row() -> None:
    D = np.array([[3.0, 1.0, 2.0]])

    distances, indices = _k_smallest(D, 3)

    assert distances.tolist() == [[1.0, 2.0, 3.0]]
    assert indices.tolist() == [[1, 2, 0]]


def test_knn_with_a_single_feature_and_a_single_sample() -> None:
    classifier = KNeighborsClassifier(n_neighbors=1).fit([[4.0]], ["only"])
    regressor = KNeighborsRegressor(n_neighbors=1).fit([[4.0]], [2.5])

    assert classifier.predict([[-9.0]]).tolist() == ["only"]
    np.testing.assert_allclose(classifier.predict_proba([[-9.0]]), [[1.0]])
    np.testing.assert_allclose(regressor.predict([[-9.0]]), [2.5])


def test_classifier_keeps_integer_labels_and_sorted_classes() -> None:
    model = KNeighborsClassifier(n_neighbors=1).fit([[0.0], [1.0], [2.0]], [30, 10, 20])

    assert model.classes_.tolist() == [10, 20, 30]
    assert model.y_fit_.tolist() == [2, 0, 1]
    assert model.predict([[1.1]]).tolist() == [10]


def test_fit_stores_a_copy_of_the_training_data() -> None:
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([0.0, 1.0, 2.0])

    model = KNeighborsRegressor(n_neighbors=1).fit(X, y)
    X[0, 0] = 99.0
    y[0] = 99.0

    assert model.X_fit_[0, 0] == 0.0
    assert model.y_fit_[0] == 0.0
    assert model.n_samples_fit_ == 3
    assert model.n_features_in_ == 1


def test_classifier_fit_stores_a_copy_of_the_training_data() -> None:
    X = np.array([[0.0], [1.0]])

    model = KNeighborsClassifier(n_neighbors=1).fit(X, [0, 1])
    X[0, 0] = 99.0

    assert model.X_fit_[0, 0] == 0.0
    assert model.n_samples_fit_ == 2
    assert model.n_features_in_ == 1


def test_classifier_with_a_single_class_predicts_it_with_probability_one() -> None:
    model = KNeighborsClassifier(n_neighbors=2).fit([[0.0], [1.0], [2.0]], ["x"] * 3)

    assert model.predict([[5.0]]).tolist() == ["x"]
    np.testing.assert_allclose(model.predict_proba([[5.0]]), [[1.0]])


def test_kneighbors_n_neighbors_argument_overrides_the_hyperparameter() -> None:
    model = KNeighborsRegressor(n_neighbors=2).fit([[0.0], [1.0], [3.0]], [0.0] * 3)

    distances, indices = model.kneighbors([[0.0]], n_neighbors=3)

    np.testing.assert_allclose(distances, [[0.0, 1.0, 3.0]])
    assert indices.tolist() == [[0, 1, 2]]


def test_kneighbors_with_return_distance_false_returns_only_indices() -> None:
    model = KNeighborsRegressor(n_neighbors=2).fit([[0.0], [1.0], [3.0]], [0.0] * 3)

    indices = model.kneighbors([[0.9]], return_distance=False)

    assert indices.tolist() == [[1, 0]]


def test_kneighbors_without_query_excludes_each_sample_from_its_neighbors() -> None:
    model = KNeighborsRegressor(n_neighbors=1).fit([[0.0], [1.0], [5.0]], [0.0] * 3)

    distances, indices = model.kneighbors()

    np.testing.assert_allclose(distances, [[1.0], [1.0], [4.0]])
    assert indices.tolist() == [[1], [0], [1]]


def test_kneighbors_without_query_keeps_a_duplicate_as_a_neighbor() -> None:
    model = KNeighborsRegressor(n_neighbors=1).fit([[2.0], [2.0], [9.0]], [0.0] * 3)

    distances, indices = model.kneighbors()

    # Only the sample itself is excluded; its duplicate is at distance 0.
    np.testing.assert_allclose(distances[:2], [[0.0], [0.0]])
    assert indices[:2].tolist() == [[1], [0]]


def test_estimator_accepts_numpy_integer_n_neighbors() -> None:
    model = KNeighborsRegressor(n_neighbors=np.int64(2))  # type: ignore[arg-type]

    model.fit([[0.0], [1.0], [2.0]], [0.0, 1.0, 2.0])

    assert model.predict([[0.2]]).shape == (1,)


def test_estimator_accepts_integer_p() -> None:
    model = KNeighborsRegressor(n_neighbors=1, p=1).fit([[0.0], [1.0]], [0.0, 1.0])

    np.testing.assert_allclose(model.predict([[0.9]]), [1.0])


# --- Errors -----------------------------------------------------------------


@pytest.mark.parametrize("estimator_class", ESTIMATORS, ids=ESTIMATOR_IDS)
@pytest.mark.parametrize(
    "n_neighbors",
    [0, -1, 2.5, 2.0, True, "3", None],
    ids=["zero", "negative", "float", "integral-float", "bool", "string", "none"],
)
def test_fit_with_invalid_n_neighbors_raises_value_error(
    estimator_class: type[KNeighborsClassifier] | type[KNeighborsRegressor],
    n_neighbors: Any,
) -> None:
    with pytest.raises(ValueError, match="n_neighbors must be an integer >= 1"):
        estimator_class(n_neighbors=n_neighbors).fit([[0.0], [1.0], [2.0]], [0, 1, 0])


@pytest.mark.parametrize("estimator_class", ESTIMATORS, ids=ESTIMATOR_IDS)
@pytest.mark.parametrize("weights", ["gaussian", "Uniform", None, 1])
def test_fit_with_invalid_weights_raises_value_error(
    estimator_class: type[KNeighborsClassifier] | type[KNeighborsRegressor],
    weights: Any,
) -> None:
    with pytest.raises(ValueError, match="weights must be one of"):
        estimator_class(weights=weights, n_neighbors=1).fit([[0.0], [1.0]], [0, 1])


@pytest.mark.parametrize("estimator_class", ESTIMATORS, ids=ESTIMATOR_IDS)
@pytest.mark.parametrize(
    ("p", "message"),
    [
        (0.5, "p must be finite and >= 1"),
        (0, "p must be finite and >= 1"),
        (np.nan, "p must be finite and >= 1"),
        (np.inf, "p must be finite and >= 1"),
        ("2", "p must be a real number"),
        (True, "p must be a real number"),
        (None, "p must be a real number"),
    ],
    ids=["below-one", "zero", "nan", "inf", "string", "bool", "none"],
)
def test_fit_with_invalid_p_raises_value_error(
    estimator_class: type[KNeighborsClassifier] | type[KNeighborsRegressor],
    p: Any,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        estimator_class(p=p, n_neighbors=1).fit([[0.0], [1.0]], [0, 1])


@pytest.mark.parametrize("estimator_class", ESTIMATORS, ids=ESTIMATOR_IDS)
def test_fit_with_more_neighbors_than_samples_raises_value_error(
    estimator_class: type[KNeighborsClassifier] | type[KNeighborsRegressor],
) -> None:
    with pytest.raises(ValueError, match=r"n_neighbors=4 must be <= n_samples=3"):
        estimator_class(n_neighbors=4).fit([[0.0], [1.0], [2.0]], [0, 1, 0])


@pytest.mark.parametrize("n_neighbors", [0, 2.5, True, 4])
def test_kneighbors_with_invalid_n_neighbors_raises_value_error(
    n_neighbors: Any,
) -> None:
    model = KNeighborsRegressor(n_neighbors=2).fit([[0.0], [1.0], [2.0]], [0.0] * 3)

    with pytest.raises(ValueError, match="n_neighbors"):
        model.kneighbors([[0.5]], n_neighbors=n_neighbors)


def test_kneighbors_without_query_needs_one_more_sample_than_neighbors() -> None:
    model = KNeighborsRegressor(n_neighbors=3).fit([[0.0], [1.0], [2.0]], [0.0] * 3)

    with pytest.raises(ValueError, match=r"n_neighbors=3 must be <= 2"):
        model.kneighbors()


@pytest.mark.parametrize("estimator_class", ESTIMATORS, ids=ESTIMATOR_IDS)
def test_methods_before_fit_raise_not_fitted_error(
    estimator_class: type[KNeighborsClassifier] | type[KNeighborsRegressor],
) -> None:
    model = estimator_class()

    with pytest.raises(NotFittedError):
        model.kneighbors([[0.0]])
    with pytest.raises(NotFittedError):
        model.predict([[0.0]])


def test_classifier_predict_proba_before_fit_raises_not_fitted_error() -> None:
    with pytest.raises(NotFittedError):
        KNeighborsClassifier().predict_proba([[0.0]])


@pytest.mark.parametrize("estimator_class", ESTIMATORS, ids=ESTIMATOR_IDS)
def test_kneighbors_with_wrong_number_of_features_raises_value_error(
    estimator_class: type[KNeighborsClassifier] | type[KNeighborsRegressor],
) -> None:
    model = estimator_class(n_neighbors=1).fit([[0.0, 1.0], [1.0, 2.0]], [0, 1])

    with pytest.raises(ValueError, match="3 features, but the estimator was fitted"):
        model.kneighbors([[0.0, 1.0, 2.0]])


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_classifier_fit_with_non_finite_float_labels_raises_value_error(
    bad: float,
) -> None:
    with pytest.raises(ValueError, match="y contains NaN or infinite"):
        KNeighborsClassifier(n_neighbors=1).fit([[0.0], [1.0]], [0.0, bad])


def test_regressor_fit_with_nan_target_raises_value_error() -> None:
    with pytest.raises(ValueError, match="NaN or infinite"):
        KNeighborsRegressor(n_neighbors=1).fit([[0.0], [1.0]], [0.0, np.nan])
