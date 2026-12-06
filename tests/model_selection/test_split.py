"""Tests for mlfs.model_selection.train_test_split."""

import re
from typing import Any

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from sklearn.model_selection import train_test_split as sk_train_test_split

from mlfs._typing import NDArray
from mlfs.model_selection import train_test_split
from mlfs.model_selection._split import _approximate_mode, _resolve_sizes


def _exact(message: str) -> str:
    """A ``match`` pattern that requires the whole message, verbatim."""
    return f"^{re.escape(message)}$"


def _class_counts(y: NDArray[Any], classes: NDArray[Any]) -> NDArray[np.intp]:
    return np.bincount(np.searchsorted(classes, y), minlength=len(classes))


def _sklearn_sizes(n: int, test_size: Any, train_size: Any) -> tuple[int, int] | str:
    try:
        train, test = sk_train_test_split(
            np.arange(n), test_size=test_size, train_size=train_size, shuffle=False
        )
    except ValueError:
        return "error"
    return len(train), len(test)


def _our_sizes(n: int, test_size: Any, train_size: Any) -> tuple[int, int] | str:
    try:
        train, test = train_test_split(
            np.arange(n), test_size=test_size, train_size=train_size, shuffle=False
        )
    except ValueError:
        return "error"
    return len(train), len(test)


# --- Known answers ---------------------------------------------------------


def test_split_without_shuffle_takes_first_rows_as_train() -> None:
    X = np.arange(12).reshape(6, 2)
    y = np.array([10, 11, 12, 13, 14, 15])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=2, shuffle=False
    )

    np.testing.assert_array_equal(X_train, [[0, 1], [2, 3], [4, 5], [6, 7]])
    np.testing.assert_array_equal(X_test, [[8, 9], [10, 11]])
    np.testing.assert_array_equal(y_train, [10, 11, 12, 13])
    np.testing.assert_array_equal(y_test, [14, 15])


def test_split_default_test_size_is_a_quarter_rounded_up() -> None:
    # 0.25 * 10 = 2.5 -> ceil 3 test rows, 7 train rows.
    train, test = train_test_split(np.arange(10), shuffle=False)

    np.testing.assert_array_equal(train, np.arange(7))
    np.testing.assert_array_equal(test, [7, 8, 9])


def test_split_default_test_size_exact_quarter() -> None:
    # 0.25 * 8 = 2 exactly: ceil must not add a row.
    train, test = train_test_split(np.arange(8), shuffle=False)

    assert (len(train), len(test)) == (6, 2)


def test_split_default_shuffle_is_true() -> None:
    train, _ = train_test_split(np.arange(100), random_state=0)

    assert not np.array_equal(train, np.sort(train))


def test_split_default_random_state_is_none_and_works() -> None:
    train, test = train_test_split(np.arange(10))

    assert (len(train), len(test)) == (7, 3)


@pytest.mark.parametrize(
    ("test_size", "train_size", "expected"),
    [
        pytest.param(0.2, None, (8, 2), id="float-test-exact-no-extra-row"),
        pytest.param(0.21, None, (7, 3), id="float-test-rounds-up"),
        pytest.param(None, 0.55, (5, 5), id="float-train-rounds-down"),
        pytest.param(None, 0.5, (5, 5), id="float-train-exact"),
        pytest.param(None, 0.99, (9, 1), id="float-train-just-below-one"),
        pytest.param(0.15, 0.8, (8, 2), id="floats-both-given"),
        pytest.param(3, None, (7, 3), id="int-test"),
        pytest.param(None, 3, (3, 7), id="int-train"),
        pytest.param(2, 3, (3, 2), id="ints-both-leave-rows-out"),
        pytest.param(3, 7, (7, 3), id="ints-sum-exactly-n"),
        pytest.param(0.5, 0.5, (5, 5), id="floats-sum-exactly-one"),
        pytest.param(1, None, (9, 1), id="int-test-lower-bound"),
        pytest.param(9, None, (1, 9), id="int-test-upper-bound"),
        pytest.param(None, 1, (1, 9), id="int-train-lower-bound"),
        pytest.param(None, 9, (9, 1), id="int-train-upper-bound"),
        pytest.param(0.3, 4, (4, 3), id="float-test-int-train"),
        pytest.param(4, 0.3, (3, 4), id="int-test-float-train"),
    ],
)
def test_resolve_sizes_known_answers(
    test_size: Any, train_size: Any, expected: tuple[int, int]
) -> None:
    assert _resolve_sizes(10, test_size, train_size) == expected


def test_split_with_both_sizes_leaves_remaining_rows_out() -> None:
    train, test = train_test_split(
        np.arange(10), test_size=2, train_size=3, shuffle=False
    )

    np.testing.assert_array_equal(train, [0, 1, 2])
    np.testing.assert_array_equal(test, [3, 4])


def test_split_accepts_numpy_scalar_sizes() -> None:
    a = train_test_split(np.arange(10), test_size=np.int64(3), shuffle=False)  # type: ignore[arg-type]
    b = train_test_split(np.arange(10), train_size=np.float64(0.7), shuffle=False)

    assert (len(a[0]), len(a[1])) == (7, 3)
    assert (len(b[0]), len(b[1])) == (7, 3)


def test_stratified_split_known_answer_counts() -> None:
    # 6 "a" and 4 "b": half of each class goes to each side (3+2 per side).
    y = np.array(["a"] * 6 + ["b"] * 4)

    y_train, y_test = train_test_split(y, test_size=5, stratify=y, random_state=0)

    np.testing.assert_array_equal(_class_counts(y_train, np.array(["a", "b"])), [3, 2])
    np.testing.assert_array_equal(_class_counts(y_test, np.array(["a", "b"])), [3, 2])


# --- Private helpers -------------------------------------------------------


@pytest.mark.parametrize(
    ("counts", "n_draws", "expected"),
    [
        pytest.param([4, 2], 3, [2, 1], id="exact-shares"),
        pytest.param([5, 2], 4, [3, 1], id="largest-remainder-wins"),
        pytest.param([6, 4], 5, [3, 2], id="half-and-half"),
        pytest.param([50, 30, 15, 5], 33, [16, 10, 5, 2], id="four-classes"),
        pytest.param([3, 3], 6, [3, 3], id="draw-everything"),
        pytest.param([3, 7], 0, [0, 0], id="draw-nothing"),
        pytest.param([9], 4, [4], id="single-class"),
    ],
)
def test_approximate_mode_known_answers(
    counts: list[int], n_draws: int, expected: list[int]
) -> None:
    # Hand-checked: floor the shares, then give the missing draws to the
    # classes with the largest fractional remainders.
    result = _approximate_mode(np.array(counts), n_draws, np.random.default_rng(0))

    np.testing.assert_array_equal(result, expected)


def test_approximate_mode_ties_are_broken_at_random_over_all_classes() -> None:
    counts = np.array([2, 2, 2])

    winners = {
        int(np.argmax(_approximate_mode(counts, 1, np.random.default_rng(seed))))
        for seed in range(40)
    }

    assert winners == {0, 1, 2}


def test_approximate_mode_partial_tie_adds_exactly_the_missing_draws() -> None:
    # Shares 2/3 * 2 each = 0.667, remainders tie for all three classes.
    result = _approximate_mode(np.array([2, 2, 2]), 2, np.random.default_rng(3))

    assert result.sum() == 2
    assert np.max(result) == 1


def test_approximate_mode_rounding_alone_would_miss_the_total() -> None:
    # Rounding each share (1/3 of 2 -> 0.67 -> 1) would give 3 draws, not 2.
    result = _approximate_mode(np.array([1, 1, 1]), 2, np.random.default_rng(0))

    assert result.sum() == 2


@given(
    counts=st.lists(st.integers(1, 40), min_size=1, max_size=6),
    data=st.data(),
    seed=st.integers(0, 2**16),
)
def test_approximate_mode_property_sum_bounds_and_closeness(
    counts: list[int], data: st.DataObject, seed: int
) -> None:
    n_draws = data.draw(st.integers(0, sum(counts)))
    counts_arr = np.array(counts)

    result = _approximate_mode(counts_arr, n_draws, np.random.default_rng(seed))

    share = counts_arr / counts_arr.sum() * n_draws
    assert result.sum() == n_draws
    assert np.all(result <= counts_arr)
    assert np.all(np.abs(result - share) < 1)


# --- Agreement with scikit-learn -------------------------------------------

SIZE_VALUES = [None, 0.1, 0.25, 0.5, 0.9, 1, 2, 5]


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 7, 10, 11, 17, 50, 101, 257, 1000])
@pytest.mark.parametrize("test_size", SIZE_VALUES)
@pytest.mark.parametrize("train_size", SIZE_VALUES)
def test_split_sizes_match_sklearn_on_a_grid(
    n: int, test_size: Any, train_size: Any
) -> None:
    assert _our_sizes(n, test_size, train_size) == _sklearn_sizes(
        n, test_size, train_size
    )


_size = st.one_of(
    st.none(),
    st.floats(0, 1.2, allow_nan=False),
    st.integers(0, 60),
)


@given(n=st.integers(1, 50), test_size=_size, train_size=_size)
def test_split_sizes_match_sklearn_property(
    n: int, test_size: Any, train_size: Any
) -> None:
    assert _our_sizes(n, test_size, train_size) == _sklearn_sizes(
        n, test_size, train_size
    )


@pytest.mark.parametrize(
    ("test_size", "train_size"),
    [(None, None), (0.3, None), (None, 0.6), (4, None), (0.2, 0.5)],
)
def test_split_without_shuffle_matches_sklearn_exactly(
    test_size: Any, train_size: Any
) -> None:
    X = np.arange(60).reshape(30, 2)
    y = np.arange(30)

    ours = train_test_split(
        X, y, test_size=test_size, train_size=train_size, shuffle=False
    )
    theirs = sk_train_test_split(
        X, y, test_size=test_size, train_size=train_size, shuffle=False
    )

    for mine, ref in zip(ours, theirs, strict=True):
        np.testing.assert_array_equal(mine, ref)


@pytest.mark.parametrize(
    ("class_sizes", "test_size"),
    [
        pytest.param([50, 30, 15, 5], 0.33, id="four-classes-float"),
        pytest.param([40, 25, 10], 20, id="three-classes-int"),
        pytest.param([70, 20, 6, 4], 0.2, id="imbalanced-small-tail"),
        pytest.param([13, 7, 5], 0.4, id="small-uneven"),
    ],
)
def test_stratified_class_counts_match_sklearn(
    class_sizes: list[int], test_size: Any
) -> None:
    labels = np.array(["ant", "bee", "cat", "dog"][: len(class_sizes)])
    y = np.repeat(labels, class_sizes)
    X = np.arange(len(y))

    _, _, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=0
    )
    _, _, ref_train, ref_test = sk_train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=0
    )

    np.testing.assert_array_equal(
        _class_counts(y_train, labels), _class_counts(ref_train, labels)
    )
    np.testing.assert_array_equal(
        _class_counts(y_test, labels), _class_counts(ref_test, labels)
    )


def test_stratified_split_with_both_sizes_matches_sklearn_counts() -> None:
    y = np.repeat(np.array(["x", "y", "z"]), [30, 20, 10])
    X = np.arange(60)

    _, _, y_train, y_test = train_test_split(
        X, y, train_size=0.5, test_size=0.2, stratify=y, random_state=0
    )
    _, _, ref_train, ref_test = sk_train_test_split(
        X, y, train_size=0.5, test_size=0.2, stratify=y, random_state=0
    )

    labels = np.array(["x", "y", "z"])
    np.testing.assert_array_equal(
        _class_counts(y_train, labels), _class_counts(ref_train, labels)
    )
    np.testing.assert_array_equal(
        _class_counts(y_test, labels), _class_counts(ref_test, labels)
    )


def test_stratified_test_allocation_rounds_from_what_train_left_over() -> None:
    # Train takes 2 of each class (an exact share), leaving 3 + 3 + 3 rows.
    # Test wants 4 of those 9: shares of 4/3 floor to 1 each, and the one
    # missing row goes to a class drawn at random.
    y = np.repeat([0, 1, 2], 5)

    _, _, y_train, y_test = train_test_split(
        np.arange(15), y, train_size=6, test_size=4, stratify=y, random_state=0
    )

    assert np.bincount(y_train).tolist() == [2, 2, 2]
    assert sorted(np.bincount(y_test, minlength=3).tolist()) == [1, 1, 2]


# --- Properties ------------------------------------------------------------


@given(
    n=st.integers(2, 60),
    data=st.data(),
    seed=st.integers(0, 2**16),
)
def test_split_property_train_and_test_partition_the_rows(
    n: int, data: st.DataObject, seed: int
) -> None:
    n_test = data.draw(st.integers(1, n - 1))

    train, test = train_test_split(np.arange(n), test_size=n_test, random_state=seed)

    assert len(test) == n_test
    np.testing.assert_array_equal(np.sort(np.concatenate([train, test])), np.arange(n))


@given(
    n=st.integers(2, 60),
    data=st.data(),
    seed=st.integers(0, 2**16),
)
def test_split_property_leftover_rows_are_disjoint_and_unique(
    n: int, data: st.DataObject, seed: int
) -> None:
    n_test = data.draw(st.integers(1, n - 1))
    n_train = data.draw(st.integers(1, n - n_test))

    train, test = train_test_split(
        np.arange(n), test_size=n_test, train_size=n_train, random_state=seed
    )

    both = np.concatenate([train, test])
    assert (len(train), len(test)) == (n_train, n_test)
    assert len(np.unique(both)) == n_train + n_test


@given(
    n=st.integers(2, 40),
    n_features=st.integers(1, 4),
    data=st.data(),
    seed=st.integers(0, 2**16),
)
def test_split_property_arrays_stay_aligned_and_rows_intact(
    n: int, n_features: int, data: st.DataObject, seed: int
) -> None:
    n_test = data.draw(st.integers(1, n - 1))
    ids = np.arange(n)
    X = np.column_stack([ids * (j + 1) for j in range(n_features)])
    labels = np.array([f"row{i}" for i in ids])

    X_tr, X_te, id_tr, id_te, lab_tr, lab_te = train_test_split(
        X, ids, labels, test_size=n_test, random_state=seed
    )

    for X_part, id_part, lab_part in ((X_tr, id_tr, lab_tr), (X_te, id_te, lab_te)):
        np.testing.assert_array_equal(X_part, X[id_part])
        np.testing.assert_array_equal(lab_part, labels[id_part])


@given(n=st.integers(2, 60), data=st.data(), seed=st.integers(0, 2**16))
def test_split_property_same_seed_reproduces_split(
    n: int, data: st.DataObject, seed: int
) -> None:
    n_test = data.draw(st.integers(1, n - 1))

    first = train_test_split(np.arange(n), test_size=n_test, random_state=seed)
    second = train_test_split(np.arange(n), test_size=n_test, random_state=seed)

    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[1], second[1])


@st.composite
def _labelled_data(draw: st.DrawFn) -> tuple[list[int], int]:
    """Class labels (each class has 2+ rows) and a valid integer test size."""
    class_sizes = draw(st.lists(st.integers(2, 15), min_size=2, max_size=4))
    y = [k for k, size in enumerate(class_sizes) for _ in range(size)]
    n, k = len(y), len(class_sizes)
    return y, draw(st.integers(k, n - k))


@given(case=_labelled_data(), seed=st.integers(0, 2**16))
def test_stratified_split_property_partition_and_proportional_counts(
    case: tuple[list[int], int], seed: int
) -> None:
    y_list, n_test = case
    y = np.array(y_list)
    n, classes = len(y), np.unique(y)
    n_train = n - n_test

    idx_train, idx_test = train_test_split(
        np.arange(n), test_size=n_test, stratify=y, random_state=seed
    )

    np.testing.assert_array_equal(
        np.sort(np.concatenate([idx_train, idx_test])), np.arange(n)
    )
    counts = _class_counts(y, classes)
    train_counts = _class_counts(y[idx_train], classes)
    test_counts = _class_counts(y[idx_test], classes)
    assert np.all(np.abs(train_counts - counts * n_train / n) < 1)
    assert np.all(np.abs(test_counts - counts * n_test / n) < 1)


def test_split_different_seeds_give_different_splits() -> None:
    a, _ = train_test_split(np.arange(100), random_state=0)
    b, _ = train_test_split(np.arange(100), random_state=1)

    assert not np.array_equal(a, b)


def test_split_does_not_modify_inputs_and_returns_copies() -> None:
    X = np.arange(20.0).reshape(10, 2)
    y = np.array(list("aabbccddee"))
    X_before, y_before = X.copy(), y.copy()

    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=5, random_state=0, stratify=y
    )
    X_train[:] = -1.0
    y_train[:] = "z"

    np.testing.assert_array_equal(X, X_before)
    np.testing.assert_array_equal(y, y_before)


def test_split_without_shuffle_returns_copies() -> None:
    X = np.arange(10)

    train, _ = train_test_split(X, shuffle=False)
    train[:] = -1

    np.testing.assert_array_equal(X, np.arange(10))


def test_split_does_not_touch_the_global_random_state() -> None:
    np.random.seed(5)  # noqa: NPY002
    before = np.random.get_state()[1].copy()  # noqa: NPY002

    train_test_split(np.arange(20), random_state=0)
    train_test_split(np.arange(20), np.arange(20), stratify=[0, 1] * 10)

    np.testing.assert_array_equal(np.random.get_state()[1], before)  # noqa: NPY002


# --- Edge cases ------------------------------------------------------------


def test_split_accepts_lists_and_returns_arrays() -> None:
    result = train_test_split(
        [1, 2, 3, 4], [[1, 1], [2, 2], [3, 3], [4, 4]], test_size=1, shuffle=False
    )

    assert all(isinstance(part, np.ndarray) for part in result)
    np.testing.assert_array_equal(result[0], [1, 2, 3])
    np.testing.assert_array_equal(result[3], [[4, 4]])


def test_split_single_array_returns_two_parts() -> None:
    result = train_test_split(np.arange(10), random_state=0)

    assert len(result) == 2


def test_split_three_arrays_returns_six_parts_in_order() -> None:
    a, b, c = np.arange(8), np.arange(8) * 2, np.arange(8) * 3

    result = train_test_split(a, b, c, test_size=2, shuffle=False)

    assert len(result) == 6
    np.testing.assert_array_equal(result[2], b[:6])
    np.testing.assert_array_equal(result[3], b[6:])
    np.testing.assert_array_equal(result[4], c[:6])
    np.testing.assert_array_equal(result[5], c[6:])


def test_split_keeps_string_dtype() -> None:
    y = np.array(["cat", "dog", "bird", "cat"])

    train, test = train_test_split(y, test_size=1, shuffle=False)

    assert train.dtype == y.dtype
    np.testing.assert_array_equal(test, ["cat"])


def test_split_keeps_integer_and_float_dtypes() -> None:
    X_train, _, y_train, _ = train_test_split(
        np.arange(6.0), np.arange(6), test_size=1, shuffle=False
    )

    assert X_train.dtype == np.float64
    assert y_train.dtype == np.arange(6).dtype


def test_split_keeps_nan_values() -> None:
    X = np.array([1.0, np.nan, 3.0, 4.0])

    train, _ = train_test_split(X, test_size=1, shuffle=False)

    assert np.isnan(train[1])


def test_split_with_two_samples_gives_one_each() -> None:
    train, test = train_test_split(np.array([7, 8]), shuffle=False)

    np.testing.assert_array_equal(train, [7])
    np.testing.assert_array_equal(test, [8])


def test_split_two_dimensional_array_keeps_rows_whole() -> None:
    X = np.arange(30).reshape(10, 3)

    train, test = train_test_split(X, test_size=4, random_state=0)

    assert train.shape == (6, 3)
    assert test.shape == (4, 3)
    np.testing.assert_array_equal(np.diff(train, axis=1), np.ones((6, 2)))
    np.testing.assert_array_equal(np.diff(test, axis=1), np.ones((4, 2)))


def test_split_generator_random_state_matches_the_same_int_seed() -> None:
    a = train_test_split(np.arange(30), random_state=np.random.default_rng(7))
    b = train_test_split(np.arange(30), random_state=7)

    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])


def test_split_generator_random_state_advances_between_calls() -> None:
    rng = np.random.default_rng(7)

    first, _ = train_test_split(np.arange(100), random_state=rng)
    second, _ = train_test_split(np.arange(100), random_state=rng)

    assert not np.array_equal(first, second)


def test_split_shuffle_false_ignores_random_state() -> None:
    a = train_test_split(np.arange(10), shuffle=False, random_state=1)
    b = train_test_split(np.arange(10), shuffle=False, random_state=2)

    np.testing.assert_array_equal(a[0], b[0])


def test_split_accepts_list_stratify() -> None:
    y = ["a", "b"] * 6

    y_train, y_test = train_test_split(y, test_size=4, stratify=y, random_state=0)

    assert sorted(y_test.tolist()) == ["a", "a", "b", "b"]
    assert len(y_train) == 8


def test_stratified_split_integer_labels_and_ties_are_deterministic_per_seed() -> None:
    y = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4])

    first = train_test_split(y, test_size=5, stratify=y, random_state=3)
    second = train_test_split(y, test_size=5, stratify=y, random_state=3)

    np.testing.assert_array_equal(first[0], second[0])
    assert np.array_equal(np.sort(first[1]), np.arange(5))


def test_stratified_split_with_two_per_class_puts_one_on_each_side() -> None:
    y = np.array(["a", "a", "b", "b", "c", "c"])

    y_train, y_test = train_test_split(y, test_size=3, stratify=y, random_state=0)

    np.testing.assert_array_equal(np.sort(y_train), ["a", "b", "c"])
    np.testing.assert_array_equal(np.sort(y_test), ["a", "b", "c"])


def test_stratified_split_accepts_train_size_equal_to_class_count() -> None:
    y = np.array(["a"] * 4 + ["b"] * 4)

    y_train, y_test = train_test_split(
        y, train_size=2, test_size=2, stratify=y, random_state=0
    )

    np.testing.assert_array_equal(np.sort(y_train), ["a", "b"])
    np.testing.assert_array_equal(np.sort(y_test), ["a", "b"])


# --- Large input -----------------------------------------------------------


def test_split_large_input_sizes_and_partition() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(5000, 3))
    y = np.arange(5000)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=0
    )

    assert (len(X_train), len(X_test)) == (4000, 1000)
    np.testing.assert_array_equal(X_train, X[y_train])
    np.testing.assert_array_equal(X_test, X[y_test])
    np.testing.assert_array_equal(
        np.sort(np.concatenate([y_train, y_test])), np.arange(5000)
    )


def test_stratified_large_input_counts_match_sklearn() -> None:
    labels = np.array(["a", "b", "c"])
    y = np.repeat(labels, [3000, 1500, 503])
    X = np.arange(len(y))

    _, _, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=0
    )
    _, _, ref_train, ref_test = sk_train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=0
    )

    np.testing.assert_array_equal(
        _class_counts(y_train, labels), _class_counts(ref_train, labels)
    )
    np.testing.assert_array_equal(
        _class_counts(y_test, labels), _class_counts(ref_test, labels)
    )


# --- Errors ----------------------------------------------------------------


def test_split_without_arrays_raises() -> None:
    with pytest.raises(ValueError, match=_exact("At least one array is required.")):
        train_test_split()


def test_split_zero_dimensional_array_raises() -> None:
    message = "Arrays must have at least one dimension, got a 0D array."
    with pytest.raises(ValueError, match=_exact(message)):
        train_test_split(np.array(3.0))


def test_split_inconsistent_lengths_raise() -> None:
    message = "Arrays have inconsistent numbers of samples: [4, 3, 4]."
    with pytest.raises(ValueError, match=_exact(message)):
        train_test_split(np.arange(4), np.arange(3), np.arange(4))


def test_split_empty_array_raises() -> None:
    message = "Arrays contain 0 samples; at least 2 are required."
    with pytest.raises(ValueError, match=_exact(message)):
        train_test_split(np.array([]))


def test_split_stratify_without_shuffle_raises() -> None:
    message = "Stratified splitting requires shuffle=True."
    with pytest.raises(ValueError, match=_exact(message)):
        train_test_split(np.arange(4), stratify=[0, 0, 1, 1], shuffle=False)


@pytest.mark.parametrize(
    ("name", "value", "type_name"),
    [
        ("test_size", "0.2", "str"),
        ("train_size", "0.2", "str"),
        ("test_size", True, "bool"),
        ("train_size", False, "bool"),
        ("test_size", [1], "list"),
    ],
)
def test_split_size_of_wrong_type_raises(name: str, value: Any, type_name: str) -> None:
    message = f"{name} must be a float in (0, 1), an int or None, got {type_name}."
    with pytest.raises(ValueError, match=_exact(message)):
        train_test_split(np.arange(10), **{name: value})


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("test_size", 0.0),
        ("test_size", 1.0),
        ("test_size", 1.5),
        ("test_size", -0.2),
        ("test_size", float("nan")),
        ("train_size", 0.0),
        ("train_size", 1.0),
        ("train_size", float("nan")),
        ("test_size", np.float64(1.0)),
    ],
)
def test_split_float_size_outside_open_unit_interval_raises(
    name: str, value: float
) -> None:
    message = f"{name}={value} must be in the open interval (0, 1)."
    with pytest.raises(ValueError, match=_exact(message)):
        train_test_split(np.arange(10), **{name: value})  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("test_size", 0),
        ("test_size", 10),
        ("test_size", 11),
        ("test_size", -1),
        ("train_size", 0),
        ("train_size", 10),
        ("train_size", np.int64(12)),
    ],
)
def test_split_int_size_out_of_range_raises(name: str, value: int) -> None:
    message = (
        f"{name}={value} must be between 1 and n_samples - 1 = 9 when given as an int."
    )
    with pytest.raises(ValueError, match=_exact(message)):
        train_test_split(np.arange(10), **{name: value})  # type: ignore[arg-type]


def test_split_float_sizes_adding_up_to_more_than_one_raise() -> None:
    message = (
        "The sum train_size + test_size = 1.1 must not exceed 1. "
        "Reduce test_size and/or train_size."
    )
    with pytest.raises(ValueError, match=_exact(message)):
        train_test_split(np.arange(10), test_size=0.5, train_size=0.6)


def test_split_int_sizes_adding_up_to_more_than_n_raise() -> None:
    message = (
        "The sum of train and test sizes = 11 must not exceed the number of "
        "samples 10. Reduce test_size and/or train_size."
    )
    with pytest.raises(ValueError, match=_exact(message)):
        train_test_split(np.arange(10), test_size=6, train_size=5)


def test_split_mixed_sizes_adding_up_to_more_than_n_raise() -> None:
    # ceil(0.5 * 10) + 6 = 11 > 10.
    message = (
        "The sum of train and test sizes = 11 must not exceed the number of "
        "samples 10. Reduce test_size and/or train_size."
    )
    with pytest.raises(ValueError, match=_exact(message)):
        train_test_split(np.arange(10), test_size=0.5, train_size=6)


def test_split_empty_train_set_from_large_test_fraction_raises() -> None:
    message = (
        "With n_samples=3, test_size=0.9 and train_size=None, the train set "
        "would be empty. Decrease test_size or increase train_size."
    )
    with pytest.raises(ValueError, match=_exact(message)):
        train_test_split(np.arange(3), test_size=0.9)


def test_split_empty_train_set_from_small_train_fraction_raises() -> None:
    message = (
        "With n_samples=5, test_size=None and train_size=0.1, the train set "
        "would be empty. Decrease test_size or increase train_size."
    )
    with pytest.raises(ValueError, match=_exact(message)):
        train_test_split(np.arange(5), train_size=0.1)


def test_split_single_sample_raises_with_default_sizes() -> None:
    message = (
        "With n_samples=1, test_size=0.25 and train_size=None, the train set "
        "would be empty. Decrease test_size or increase train_size."
    )
    with pytest.raises(ValueError, match=_exact(message)):
        train_test_split(np.arange(1))


def test_split_invalid_random_state_raises() -> None:
    message = "random_state must be None, an int or a numpy.random.Generator, got str."
    with pytest.raises(ValueError, match=_exact(message)):
        train_test_split(np.arange(10), random_state="seed")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "stratify",
    [
        pytest.param([0, 1, 0], id="wrong-length"),
        pytest.param([[0, 1], [0, 1], [0, 1], [0, 1]], id="two-dimensional"),
    ],
)
def test_split_stratify_of_wrong_shape_raises(stratify: Any) -> None:
    shape = np.asarray(stratify).shape
    message = f"stratify must be a 1D array of length 4, got shape {shape}."
    with pytest.raises(ValueError, match=_exact(message)):
        train_test_split(np.arange(4), stratify=stratify, random_state=0)


def test_split_stratify_with_nan_labels_raises() -> None:
    message = "y contains NaN or infinite values."
    with pytest.raises(ValueError, match=_exact(message)):
        train_test_split(
            np.arange(4), stratify=[0.0, 0.0, np.nan, np.nan], random_state=0
        )


def test_split_stratify_with_singleton_class_raises() -> None:
    message = (
        "The least populated class in stratify has only 1 member, which is too "
        "few. The minimum number of members in any class cannot be less than 2."
    )
    with pytest.raises(ValueError, match=_exact(message)):
        train_test_split(np.arange(5), stratify=[0, 0, 0, 1, 2], test_size=2)


def test_split_stratify_with_too_small_train_set_raises() -> None:
    y = ["a", "a", "b", "b", "c", "c", "c", "c"]
    message = (
        "The train size = 2 must be greater than or equal to the number of classes = 3."
    )
    with pytest.raises(ValueError, match=_exact(message)):
        train_test_split(np.arange(8), stratify=y, train_size=2, test_size=3)


def test_split_stratify_with_too_small_test_set_raises() -> None:
    y = ["a", "a", "b", "b", "c", "c", "c", "c"]
    message = (
        "The test size = 2 must be greater than or equal to the number of classes = 3."
    )
    with pytest.raises(ValueError, match=_exact(message)):
        train_test_split(np.arange(8), stratify=y, test_size=2)
