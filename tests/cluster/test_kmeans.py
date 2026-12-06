"""Tests for mlfs.cluster.KMeans."""

import re
from typing import Any

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from sklearn.cluster import KMeans as SklearnKMeans

from mlfs._typing import FloatArray
from mlfs.cluster import KMeans
from mlfs.exceptions import NotFittedError
from mlfs.utils.estimator_checks import check_estimator

# Two obvious clusters, shared by several known-answer tests.
_TWO_BLOBS = [[0, 0], [0, 2], [10, 10], [10, 12]]
_TWO_BLOBS_INIT = [[0, 0], [10, 10]]


def _blobs(seed: int, n_per_cluster: int = 20, spread: float = 0.5) -> FloatArray:
    """Three well-separated Gaussian blobs, rows grouped by blob."""
    rng = np.random.default_rng(seed)
    centers = np.array([[0.0, 0.0], [20.0, 0.0], [0.0, 20.0]])
    return np.vstack(
        [c + spread * rng.normal(size=(n_per_cluster, 2)) for c in centers]
    )


def _same_partition(a: Any, b: Any) -> bool:
    """True if two label vectors group the samples identically (up to renaming)."""
    a, b = np.asarray(a), np.asarray(b)
    return bool(np.array_equal(a[:, None] == a[None, :], b[:, None] == b[None, :]))


def _brute_force_inertia(X: FloatArray, centers: FloatArray) -> float:
    """Inertia by explicit differences: independent of the library's formula."""
    diff = X[:, None, :] - centers[None, :, :]
    return float(np.sum(np.min(np.sum(diff**2, axis=2), axis=1)))


# --- Contract ---------------------------------------------------------------


@pytest.mark.parametrize(
    "estimator",
    [
        KMeans(),
        KMeans(n_clusters=3, init="random"),
        KMeans(n_clusters=2, n_init=1, max_iter=2),
        KMeans(n_clusters=4, n_init=3, tol=0.0),
    ],
    ids=["defaults", "random-init", "few-iterations", "zero-tol"],
)
def test_kmeans_satisfies_estimator_contract(estimator: KMeans) -> None:
    check_estimator(estimator)


# --- Known answers ----------------------------------------------------------


def test_fit_with_two_obvious_clusters_finds_their_means() -> None:
    model = KMeans(n_clusters=2, init=_TWO_BLOBS_INIT).fit(_TWO_BLOBS)

    # Cluster 0 = {(0,0), (0,2)} has mean (0,1); cluster 1 has mean (10,11).
    np.testing.assert_allclose(model.cluster_centers_, [[0, 1], [10, 11]])
    np.testing.assert_array_equal(model.labels_, [0, 0, 1, 1])
    # Every point is at distance 1 from its center, so inertia = 4 * 1.
    assert model.inertia_ == pytest.approx(4.0)


def test_fit_with_two_obvious_clusters_converges_in_two_iterations() -> None:
    model = KMeans(n_clusters=2, init=_TWO_BLOBS_INIT).fit(_TWO_BLOBS)

    # Iteration 1 assigns and moves the centers; iteration 2 repeats the same
    # assignment, which is the strict convergence signal.
    assert model.n_iter_ == 2


def test_fit_with_one_cluster_gives_the_mean_of_the_data() -> None:
    model = KMeans(n_clusters=1).fit([[1], [2], [6]])

    # mean = 3; inertia = (1-3)^2 + (2-3)^2 + (6-3)^2 = 4 + 1 + 9.
    np.testing.assert_allclose(model.cluster_centers_, [[3]])
    assert model.inertia_ == pytest.approx(14.0)
    np.testing.assert_array_equal(model.labels_, [0, 0, 0])


def test_fit_with_as_many_clusters_as_samples_gives_zero_inertia() -> None:
    X = [[0.0, 0.0], [1.0, 5.0], [7.0, 2.0], [3.0, 3.0]]

    model = KMeans(n_clusters=4, random_state=0).fit(X)

    assert model.inertia_ == pytest.approx(0.0, abs=1e-12)
    assert sorted(model.labels_) == [0, 1, 2, 3]  # each point alone


@pytest.mark.parametrize("init", ["k-means++", "random"])
def test_fit_with_well_separated_blobs_recovers_them_exactly(init: str) -> None:
    X = _blobs(seed=0)
    truth = np.repeat([0, 1, 2], 20)

    model = KMeans(n_clusters=3, init=init, random_state=0).fit(X)

    assert _same_partition(model.labels_, truth)


def test_transform_returns_distances_to_every_center() -> None:
    model = KMeans(n_clusters=2, init=_TWO_BLOBS_INIT).fit(_TWO_BLOBS)

    distances = model.transform([[0, 1], [10, 11]])

    # Centers are (0,1) and (10,11): the point (0,1) is at 0 and
    # sqrt(10^2 + 10^2) from them. Atol absorbs the ~1e-8 cancellation error
    # of the squared-distance expansion at a distance of exactly 0.
    root = np.sqrt(200.0)
    np.testing.assert_allclose(distances, [[0, root], [root, 0]], atol=1e-6)


def test_score_is_minus_the_inertia_of_the_given_samples() -> None:
    model = KMeans(n_clusters=2, init=_TWO_BLOBS_INIT).fit(_TWO_BLOBS)

    # (1,1) is at squared distance 1 + 0 from (0,1); (9,11) likewise from
    # (10,11). Total inertia 2.
    assert model.score([[1, 1], [9, 11]]) == pytest.approx(-2.0)


def test_score_on_training_data_equals_minus_inertia_attribute() -> None:
    X = _blobs(seed=1)
    model = KMeans(n_clusters=3, random_state=0).fit(X)

    assert model.score(X) == pytest.approx(-model.inertia_)


def test_predict_assigns_new_points_to_the_nearest_center() -> None:
    model = KMeans(n_clusters=2, init=_TWO_BLOBS_INIT).fit(_TWO_BLOBS)

    labels = model.predict([[-5, 0], [4, 4], [6, 6], [100, 100]])

    # The midpoint of the centers (0,1) and (10,11) is (5,6); (4,4) is on the
    # first side and (6,6) on the second.
    np.testing.assert_array_equal(labels, [0, 0, 1, 1])


def test_fit_predict_returns_the_training_labels() -> None:
    X = _blobs(seed=2)

    model = KMeans(n_clusters=3, random_state=0)
    labels = model.fit_predict(X)

    np.testing.assert_array_equal(labels, model.labels_)


def test_fit_transform_equals_fit_then_transform() -> None:
    X = _blobs(seed=3)

    combined = KMeans(n_clusters=3, random_state=0).fit_transform(X)
    separate = KMeans(n_clusters=3, random_state=0).fit(X).transform(X)

    np.testing.assert_array_equal(combined, separate)


# --- Reference: scikit-learn ------------------------------------------------

# Random seeding (random or k-means++) cannot match scikit-learn draw for draw,
# since the two libraries consume random numbers differently. So the Lloyd
# iterations are compared from the *same explicit starting centers*, and the
# seeding strategies only on a statistic that does not depend on the draw.


def _noisy_data_and_init(seed: int, n_clusters: int) -> tuple[FloatArray, FloatArray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(80, 3)) + 2.0 * rng.integers(0, 3, size=(80, 1))
    init = X[rng.choice(80, size=n_clusters, replace=False)]
    return X, init


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
@pytest.mark.parametrize("tol", [1e-4, 1e-1], ids=["tight-tol", "loose-tol"])
def test_lloyd_from_same_init_matches_scikit_learn(seed: int, tol: float) -> None:
    X, init = _noisy_data_and_init(seed, n_clusters=4)

    ours = KMeans(n_clusters=4, init=init, tol=tol).fit(X)
    theirs = SklearnKMeans(
        n_clusters=4, init=init, n_init=1, algorithm="lloyd", tol=tol
    ).fit(X)

    np.testing.assert_array_equal(ours.labels_, theirs.labels_)
    assert ours.n_iter_ == theirs.n_iter_
    # Same arithmetic up to summation order, so a tight tolerance is enough.
    np.testing.assert_allclose(ours.cluster_centers_, theirs.cluster_centers_)
    assert ours.inertia_ == pytest.approx(theirs.inertia_)
    np.testing.assert_allclose(
        ours.transform(X), theirs.transform(X), rtol=1e-7, atol=1e-6
    )


def test_score_matches_scikit_learn_on_new_data() -> None:
    X, init = _noisy_data_and_init(seed=5, n_clusters=3)
    X_new = np.random.default_rng(6).normal(size=(10, 3)) + 2.0

    ours = KMeans(n_clusters=3, init=init).fit(X)
    theirs = SklearnKMeans(n_clusters=3, init=init, n_init=1, algorithm="lloyd").fit(X)

    assert ours.score(X_new) == pytest.approx(theirs.score(X_new))


def test_kmeans_plus_plus_reaches_scikit_learn_inertia_on_separated_blobs() -> None:
    X = _blobs(seed=4)

    ours = KMeans(n_clusters=3, random_state=0).fit(X)
    theirs = SklearnKMeans(n_clusters=3, n_init=10, random_state=0).fit(X)

    # Both find the global optimum of well-separated blobs; the loose rtol
    # only absorbs summation-order differences.
    assert ours.inertia_ == pytest.approx(theirs.inertia_, rel=1e-6)


# --- Properties -------------------------------------------------------------


def test_inertia_never_increases_with_more_iterations() -> None:
    X, init = _noisy_data_and_init(seed=7, n_clusters=5)

    inertias = [
        KMeans(n_clusters=5, init=init, max_iter=m, tol=0.0).fit(X).inertia_
        for m in range(1, 9)
    ]

    # Each Lloyd step cannot increase the objective; the slack only absorbs
    # floating-point noise.
    assert np.all(np.diff(inertias) <= 1e-9)


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_more_initializations_never_give_higher_inertia(seed: int) -> None:
    X, _ = _noisy_data_and_init(seed=10, n_clusters=5)

    single = KMeans(n_clusters=5, init="random", n_init=1, random_state=seed).fit(X)
    several = KMeans(n_clusters=5, init="random", n_init=6, random_state=seed).fit(X)

    # Both draw their first initialization from the same seed, so the first
    # run of ``several`` is exactly ``single``.
    assert several.inertia_ <= single.inertia_


@pytest.mark.parametrize("init", ["k-means++", "random"])
def test_fit_with_same_seed_is_deterministic(init: str) -> None:
    X, _ = _noisy_data_and_init(seed=11, n_clusters=4)

    first = KMeans(n_clusters=4, init=init, n_init=3, random_state=42).fit(X)
    second = KMeans(n_clusters=4, init=init, n_init=3, random_state=42).fit(X)

    np.testing.assert_array_equal(first.cluster_centers_, second.cluster_centers_)
    np.testing.assert_array_equal(first.labels_, second.labels_)


def test_fit_accepts_a_numpy_generator_as_random_state() -> None:
    X = _blobs(seed=5)

    model = KMeans(n_clusters=3, random_state=np.random.default_rng(0)).fit(X)

    assert model.cluster_centers_.shape == (3, 2)


def test_tol_is_scale_free() -> None:
    X, init = _noisy_data_and_init(seed=12, n_clusters=4)

    small = KMeans(n_clusters=4, init=init, tol=1e-2).fit(X)
    scaled = KMeans(n_clusters=4, init=init * 1000.0, tol=1e-2).fit(X * 1000.0)

    # The same problem in other units must stop at the same iteration.
    assert scaled.n_iter_ == small.n_iter_
    np.testing.assert_array_equal(scaled.labels_, small.labels_)


@given(
    X=hnp.arrays(
        np.float64,
        hnp.array_shapes(min_dims=2, max_dims=2, min_side=2, max_side=12),
        elements=st.floats(-100, 100),
    )
)
def test_fit_inertia_matches_brute_force_and_beats_initial_centers(
    X: FloatArray,
) -> None:
    init = X[:2]

    model = KMeans(n_clusters=2, init=init).fit(X)

    # Brute force is independent of the library's distance formula. The
    # tolerance covers the cancellation of the expansion on near-ties.
    assert model.inertia_ == pytest.approx(
        _brute_force_inertia(X, model.cluster_centers_), rel=1e-6, abs=1e-6
    )
    assert model.inertia_ <= _brute_force_inertia(X, init) + 1e-6
    assert set(model.labels_) <= {0, 1}
    np.testing.assert_array_equal(model.predict(X), model.labels_)


# --- Edge cases -------------------------------------------------------------


def test_fit_relocates_an_empty_cluster_to_the_farthest_point() -> None:
    X = [[0], [1], [2], [10]]

    # Center 100 attracts nothing in the first iteration, so it is moved to
    # the point farthest from its own center, 10, instead of becoming NaN.
    model = KMeans(n_clusters=2, init=[[0], [100]]).fit(X)

    # Iter 1: centers -> (mean 3.25, relocated 10). Iter 2: {0,1,2} and {10},
    # centers -> (1, 10). Iter 3: same assignment, converged.
    np.testing.assert_allclose(model.cluster_centers_, [[1], [10]])
    np.testing.assert_array_equal(model.labels_, [0, 0, 0, 1])
    assert model.n_iter_ == 3
    assert model.inertia_ == pytest.approx(2.0)


def test_fit_relocates_several_empty_clusters_without_emptying_others() -> None:
    X = [[0], [1], [2], [10]]

    model = KMeans(n_clusters=3, init=[[0], [100], [200]]).fit(X)

    assert np.all(np.isfinite(model.cluster_centers_))
    # The best 3-way split of {0, 1, 2, 10} has inertia 0.5 ({0,1},{2},{10} or
    # {0},{1,2},{10}).
    assert model.inertia_ == pytest.approx(0.5)
    assert sorted(set(model.labels_)) == [0, 1, 2]


def test_fit_with_explicit_init_ignores_n_init() -> None:
    X, init = _noisy_data_and_init(seed=13, n_clusters=3)

    once = KMeans(n_clusters=3, init=init, n_init=1).fit(X)
    many = KMeans(n_clusters=3, init=init, n_init=50).fit(X)

    np.testing.assert_array_equal(once.cluster_centers_, many.cluster_centers_)


def test_fit_does_not_modify_the_explicit_init_array() -> None:
    X, init = _noisy_data_and_init(seed=14, n_clusters=3)
    init_before = init.copy()

    KMeans(n_clusters=3, init=init).fit(X)

    np.testing.assert_array_equal(init, init_before)


def test_fit_with_a_single_feature_works() -> None:
    X = [[1.0], [2.0], [10.0], [11.0]]

    model = KMeans(n_clusters=2, random_state=0).fit(X)

    assert _same_partition(model.labels_, [0, 0, 1, 1])
    assert model.inertia_ == pytest.approx(1.0)  # 4 * 0.5**2


def test_fit_with_a_single_sample_gives_that_sample_as_center() -> None:
    model = KMeans(n_clusters=1).fit([[5.0, -1.0]])

    np.testing.assert_allclose(model.cluster_centers_, [[5.0, -1.0]])
    assert model.inertia_ == 0.0


@pytest.mark.parametrize("init", ["k-means++", "random"])
def test_fit_with_duplicate_points_and_enough_distinct_ones_works(init: str) -> None:
    X = [[1.0], [1.0], [1.0], [5.0]]

    model = KMeans(n_clusters=2, init=init, random_state=0).fit(X)

    assert model.inertia_ == pytest.approx(0.0)
    np.testing.assert_array_equal(model.labels_[:3], [model.labels_[0]] * 3)


def test_fit_with_max_iter_one_stops_after_one_iteration() -> None:
    X, init = _noisy_data_and_init(seed=15, n_clusters=4)

    model = KMeans(n_clusters=4, init=init, max_iter=1).fit(X)

    assert model.n_iter_ == 1
    # labels_ must still match predict even though the run did not converge.
    np.testing.assert_array_equal(model.predict(X), model.labels_)


def test_fit_with_huge_tol_stops_after_the_first_update() -> None:
    X, init = _noisy_data_and_init(seed=16, n_clusters=4)

    model = KMeans(n_clusters=4, init=init, tol=1e12).fit(X)

    assert model.n_iter_ == 1


def test_fit_accepts_integer_tol_and_numpy_integer_hyperparameters() -> None:
    params: dict[str, Any] = {"n_clusters": np.int64(2), "n_init": np.int64(1)}

    model = KMeans(tol=0, **params).fit(_TWO_BLOBS)

    assert model.cluster_centers_.shape == (2, 2)


def test_refit_replaces_previous_results() -> None:
    model = KMeans(n_clusters=2, init=_TWO_BLOBS_INIT)
    model.fit(_TWO_BLOBS)

    model.fit([[0.0, 0.0], [0.0, 1.0], [5.0, 5.0]])

    assert model.labels_.shape == (3,)


# --- Errors -----------------------------------------------------------------

_TOL_MSG = "tol must be a finite number >= 0, got {}."


def _exactly(message: str) -> str:
    """Regex that matches the whole error message, not just a fragment of it."""
    return f"^{re.escape(message)}$"


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"n_clusters": 0}, "n_clusters must be >= 1, got 0."),
        ({"n_clusters": -2}, "n_clusters must be >= 1, got -2."),
        ({"n_clusters": 2.0}, "n_clusters must be an int, got 2.0."),
        ({"n_clusters": True}, "n_clusters must be an int, got True."),
        ({"n_clusters": "3"}, "n_clusters must be an int, got '3'."),
        ({"n_clusters": None}, "n_clusters must be an int, got None."),
        ({"n_init": 0}, "n_init must be >= 1, got 0."),
        ({"n_init": 1.5}, "n_init must be an int, got 1.5."),
        ({"n_init": True}, "n_init must be an int, got True."),
        ({"max_iter": 0}, "max_iter must be >= 1, got 0."),
        ({"max_iter": 10.0}, "max_iter must be an int, got 10.0."),
        ({"max_iter": True}, "max_iter must be an int, got True."),
        ({"tol": -1e-3}, _TOL_MSG.format(-0.001)),
        ({"tol": float("nan")}, _TOL_MSG.format("nan")),
        ({"tol": float("inf")}, _TOL_MSG.format("inf")),
        ({"tol": True}, _TOL_MSG.format("True")),
        ({"tol": "small"}, _TOL_MSG.format("'small'")),
        (
            {"init": "forgy"},
            "init must be one of ('k-means++', 'random') or an array of "
            "starting centers, got 'forgy'.",
        ),
        (
            {"init": [[0, 0, 0], [1, 1, 1]]},
            "init has 3 features but X has 2.",
        ),
        ({"init": [[0, 0]]}, "init has 1 centers but n_clusters=2."),
        (
            {"init": [0, 1]},
            "Expected a 2D array, got a 1D array with shape (2,).",
        ),
        ({"init": [[0, 0], [np.nan, 1]]}, "Input contains NaN or infinite values."),
        (
            {"random_state": "seed"},
            "random_state must be None, an int or a numpy.random.Generator, got str.",
        ),
    ],
    ids=lambda v: str(v) if isinstance(v, str) else "",
)
def test_fit_with_invalid_hyperparameter_raises_value_error(
    params: dict[str, Any], message: str
) -> None:
    kwargs: dict[str, Any] = {"n_clusters": 2, **params}

    with pytest.raises(ValueError, match=_exactly(message)):
        KMeans(**kwargs).fit(_TWO_BLOBS)


def test_fit_with_more_clusters_than_samples_raises_value_error() -> None:
    message = "n_clusters=5 cannot exceed the number of samples (4)."

    with pytest.raises(ValueError, match=_exactly(message)):
        KMeans(n_clusters=5).fit(_TWO_BLOBS)


@pytest.mark.parametrize("init", ["k-means++", "random"])
def test_fit_with_fewer_distinct_points_than_clusters_raises_value_error(
    init: str,
) -> None:
    X = [[1.0, 1.0], [1.0, 1.0], [2.0, 2.0], [2.0, 2.0]]
    message = (
        "X has only 2 distinct points, fewer than n_clusters=3. Reduce "
        "n_clusters or pass explicit starting centers with init."
    )

    with pytest.raises(ValueError, match=_exactly(message)):
        KMeans(n_clusters=3, init=init).fit(X)


@pytest.mark.parametrize("init", ["k-means++", "random"])
def test_fit_counts_distinct_rows_not_distinct_values(init: str) -> None:
    # Guards against np.unique without axis=0: it would flatten the matrix to
    # the 4 distinct values {1, 2, 3, 4} and accept 3 clusters from 2 rows.
    X = [[1, 2], [1, 2], [3, 4]]

    with pytest.raises(ValueError, match="only 2 distinct points"):
        KMeans(n_clusters=3, init=init).fit(X)


@pytest.mark.parametrize("method", ["predict", "transform", "score"])
def test_methods_before_fit_raise_not_fitted_error(method: str) -> None:
    with pytest.raises(NotFittedError):
        getattr(KMeans(n_clusters=2), method)(_TWO_BLOBS)


@pytest.mark.parametrize("method", ["predict", "transform", "score"])
def test_methods_with_wrong_number_of_features_raise_value_error(method: str) -> None:
    model = KMeans(n_clusters=2, init=_TWO_BLOBS_INIT).fit(_TWO_BLOBS)
    message = "X has 3 features, but the estimator was fitted with 2 features."

    with pytest.raises(ValueError, match=_exactly(message)):
        getattr(model, method)([[1.0, 2.0, 3.0]])


@pytest.mark.parametrize("method", ["predict", "transform", "score"])
def test_methods_with_nan_input_raise_value_error(method: str) -> None:
    model = KMeans(n_clusters=2, init=_TWO_BLOBS_INIT).fit(_TWO_BLOBS)

    with pytest.raises(
        ValueError, match=_exactly("Input contains NaN or infinite values.")
    ):
        getattr(model, method)([[np.nan, 1.0]])


# --- Mutation hardening -----------------------------------------------------
# Each test names the bug it guards against.


def test_default_hyperparameters_are_the_documented_ones() -> None:
    # Guards against a silently changed default (n_clusters=9, n_init=11, ...).
    assert KMeans().get_params() == {
        "n_clusters": 8,
        "init": "k-means++",
        "n_init": 10,
        "max_iter": 300,
        "tol": 1e-4,
        "random_state": None,
    }


@pytest.mark.parametrize("seed", range(50))
def test_kmeans_plus_plus_with_exactly_k_distinct_points_picks_each_once(
    seed: int,
) -> None:
    # Guards against a wrong d2 update (X + center, no axis, dropped p): a
    # chosen point must have probability 0, so with k distinct points every
    # one is picked exactly once, whatever the duplicates and the offset.
    X = np.array([[1, 1]] * 3 + [[3, 5]] * 2 + [[-4, 2]], dtype=np.float64)

    centers = KMeans._kmeans_plus_plus(X, 3, np.random.default_rng(seed))

    np.testing.assert_array_equal(np.unique(centers, axis=0), np.unique(X, axis=0))


def test_random_init_draws_distinct_points_from_the_generator() -> None:
    # Guards against a mis-built random draw (no size, replace=True, wrong
    # population, branch swapped with k-means++).
    X, _ = _noisy_data_and_init(seed=10, n_clusters=4)
    distinct = np.unique(X, axis=0, return_index=True)[1]
    chosen = np.random.default_rng(0).choice(distinct, size=4, replace=False)

    ours = KMeans(n_clusters=4, init="random", n_init=1, random_state=0).fit(X)
    expected = KMeans(n_clusters=4, init=X[chosen], n_init=1).fit(X)

    np.testing.assert_array_equal(ours.cluster_centers_, expected.cluster_centers_)
    np.testing.assert_array_equal(ours.labels_, expected.labels_)
    assert ours.n_iter_ == expected.n_iter_


def test_kmeans_plus_plus_init_seeds_from_the_kmeans_plus_plus_draw() -> None:
    # Guards against swapping the "random" and "k-means++" branches.
    X, _ = _noisy_data_and_init(seed=10, n_clusters=4)
    seeds = KMeans._kmeans_plus_plus(X, 4, np.random.default_rng(0))

    ours = KMeans(n_clusters=4, init="k-means++", n_init=1, random_state=0).fit(X)
    expected = KMeans(n_clusters=4, init=seeds, n_init=1).fit(X)

    np.testing.assert_array_equal(ours.cluster_centers_, expected.cluster_centers_)
    np.testing.assert_array_equal(ours.labels_, expected.labels_)
    assert ours.n_iter_ == expected.n_iter_


def test_the_two_string_inits_draw_different_starting_centers() -> None:
    # Makes the two pinned draws above distinguishable, so that a swap is
    # caught: the same seed must not lead both branches to the same start.
    X, _ = _noisy_data_and_init(seed=10, n_clusters=4)
    distinct = np.unique(X, axis=0, return_index=True)[1]
    random_start = X[np.random.default_rng(0).choice(distinct, size=4, replace=False)]
    plus_plus_start = KMeans._kmeans_plus_plus(X, 4, np.random.default_rng(0))

    assert not np.array_equal(random_start, plus_plus_start)


@pytest.mark.parametrize("init", ["random", "k-means++"])
def test_n_init_keeps_the_run_with_the_lowest_inertia(init: str) -> None:
    # Guards against n_init being ignored, and against comparing the wrong
    # tuple fields when picking the best run.
    X, _ = _noisy_data_and_init(seed=10, n_clusters=5)
    # Five n_init=1 fits sharing one generator consume it exactly like one
    # n_init=5 fit, so they replay its five runs.
    rng = np.random.default_rng(4)
    runs = [
        KMeans(n_clusters=5, init=init, n_init=1, random_state=rng).fit(X)
        for _ in range(5)
    ]
    inertias = np.array([run.inertia_ for run in runs])

    best = KMeans(n_clusters=5, init=init, n_init=5, random_state=4).fit(X)

    assert len(np.unique(inertias.round(6))) > 1  # the runs really differ
    assert best.inertia_ == inertias.min()
    np.testing.assert_array_equal(
        best.cluster_centers_, runs[int(np.argmin(inertias))].cluster_centers_
    )


def test_tol_uses_the_variance_of_each_feature_separately() -> None:
    # Guards against a variance over the flattened matrix or over rows: with
    # one feature around 1000 it is ~70000x larger, which would stop at once.
    rng = np.random.default_rng(3)
    X = (
        rng.normal(size=(80, 2))
        + np.array([0.0, 1000.0])
        + 2.0 * rng.integers(0, 3, size=(80, 1))
    )
    init = X[rng.choice(80, size=5, replace=False)]

    ours = KMeans(n_clusters=5, init=init, tol=1.0).fit(X)
    theirs = SklearnKMeans(
        n_clusters=5, init=init, n_init=1, algorithm="lloyd", tol=1.0
    ).fit(X)

    assert ours.n_iter_ == theirs.n_iter_ == 2


def test_fit_stops_when_the_center_shift_is_below_tol() -> None:
    # Guards against a wrong shift sign, (new + old)**2 instead of
    # (new - old)**2. Here shift = 2 and (new + old)**2 = 842, while the
    # threshold is 0.5 * mean feature variance (25.5) = 12.75. (The huge-tol
    # test cannot see this: 1e12 exceeds both quantities.)
    model = KMeans(n_clusters=2, init=_TWO_BLOBS_INIT, tol=0.5).fit(_TWO_BLOBS)

    assert model.n_iter_ == 1


def test_fit_stops_when_the_center_shift_equals_tol_exactly() -> None:
    # Guards against `shift <= tol` becoming `shift < tol`. Centers move from
    # (0, 1) to (0, 2): shift = 1. Variance of X is 1.25 and 0.8 * 1.25 == 1.0
    # exactly in floating point, so the threshold equals the shift.
    X = [[0], [1], [2], [3]]

    model = KMeans(n_clusters=2, init=[[0], [1]], tol=0.8).fit(X)

    assert model.n_iter_ == 1


def test_fit_updates_centers_when_every_point_starts_in_cluster_one() -> None:
    # Guards against the "previous labels" sentinel colliding with real
    # labels: all points start in cluster 1, which would look converged.
    X = [[0], [1], [2], [10]]

    model = KMeans(n_clusters=2, init=[[50], [0]]).fit(X)

    # Iter 1: cluster 0 is empty and takes the farthest point, 10; cluster 1
    # moves to the mean 3.25. Iter 2: {0,1,2} and {10}, centers (10, 1).
    # Iter 3: unchanged assignment.
    np.testing.assert_allclose(model.cluster_centers_, [[10], [1]])
    assert model.n_iter_ == 3


def test_score_uses_the_nearest_center_of_every_new_point() -> None:
    # Guards against scoring with the wrong labels. Centers are (0,1) and
    # (10,11). (0,0): 1 from the first. (12,11): 4 from the second.
    # (3,1): 9 from the first. Total 14.
    model = KMeans(n_clusters=2, init=_TWO_BLOBS_INIT).fit(_TWO_BLOBS)

    assert model.score([[0, 0], [12, 11], [3, 1]]) == pytest.approx(-14.0)


def test_update_centers_relocates_empty_clusters_one_at_a_time() -> None:
    # Guards against the relocation bookkeeping: robbing single-point
    # clusters (> 1), wrong source count after a move (-= 1), and a second
    # relocation taking a point from a cluster the first one left with one.
    # Clusters: 0 = {x=0, 1, 4}, 1 = {x=10} (never movable), 2 and 3 empty.
    # All d2 are below 1 so a +1.0 sentinel would win if it were wrong.
    X = np.array([[0.0], [1.0], [4.0], [10.0]])
    labels = np.array([0, 0, 0, 1])
    d2_min = np.array([0.6, 0.5, 0.4, 0.9])
    centers = np.array([[1.0], [10.0], [50.0], [60.0]])

    new = KMeans._update_centers(X, centers, labels, d2_min)

    # Nonempty means use the original assignment: 5/3 and 10. Cluster 2 takes
    # x=0 (d2 .6); cluster 3 then takes x=1 (.5) from the cluster that still
    # has two points.
    np.testing.assert_allclose(new, [[5 / 3], [10.0], [0.0], [1.0]])


def test_update_centers_never_takes_a_point_back_from_a_relocated_cluster() -> None:
    # Guards against `counts[j] = 1` being wrong or the source count growing:
    # cluster 0 has 2 points, so after losing one it must not lose another,
    # and the freshly filled cluster 3 (d2 .8) must not be robbed either.
    X = np.array([[100.0], [101.0], [7.0], [8.0], [9.0], [50.0]])
    labels = np.array([0, 0, 1, 1, 1, 2])
    d2_min = np.array([0.8, 0.7, 0.1, 0.2, 0.3, 0.95])
    centers = np.array([[100.0], [8.0], [50.0], [-1.0], [-2.0]])

    new = KMeans._update_centers(X, centers, labels, d2_min)

    # Cluster 3 takes x=100 (.8); cluster 4 then takes x=9 (.3) from cluster
    # 1, not x=101 (cluster 0 is down to one point) and not x=100 again.
    np.testing.assert_allclose(new, [[100.5], [8.0], [50.0], [100.0], [9.0]])
