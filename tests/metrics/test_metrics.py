"""Tests for mlfs.metrics.

Expected values are derived by hand (arithmetic in comments), from
mathematical properties (Hypothesis), or from scikit-learn as an independent
reference.
"""

import re
from collections.abc import Callable

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from sklearn import metrics as sk_metrics

from mlfs._typing import ArrayLike, FloatArray, NDArray
from mlfs.metrics import accuracy_score, log_loss, mean_squared_error, r2_score

# Bounded so that squaring and summing never overflows.
finite_floats = st.floats(
    min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False
)
target_pairs = st.integers(min_value=1, max_value=30).flatmap(
    lambda n: st.tuples(
        hnp.arrays(np.float64, n, elements=finite_floats),
        hnp.arrays(np.float64, n, elements=finite_floats),
    )
)
targets = hnp.arrays(
    np.float64, st.integers(min_value=1, max_value=30), elements=finite_floats
)
label_pairs = st.integers(min_value=1, max_value=30).flatmap(
    lambda n: st.tuples(
        hnp.arrays(np.int64, n, elements=st.integers(0, 3)),
        hnp.arrays(np.int64, n, elements=st.integers(0, 3)),
    )
)


@pytest.fixture
def noisy_regression_targets() -> tuple[FloatArray, FloatArray]:
    rng = np.random.default_rng(0)
    y_true = rng.normal(size=50)
    y_pred = y_true + rng.normal(scale=0.3, size=50)
    return y_true, y_pred


# --- mean_squared_error: known answers ----------------------------------------


def test_mean_squared_error_with_one_wrong_prediction_returns_mean_of_squares() -> None:
    y_true = [1.0, 2.0, 3.0]
    y_pred = [1.0, 2.0, 5.0]

    result = mean_squared_error(y_true, y_pred)

    # (0^2 + 0^2 + 2^2) / 3 = 4 / 3
    assert result == pytest.approx(4 / 3)


def test_mean_squared_error_with_mixed_errors_returns_mean_of_squares() -> None:
    y_true = [0.0, 0.0, 0.0, 0.0]
    y_pred = [1.0, -1.0, 3.0, 0.0]

    result = mean_squared_error(y_true, y_pred)

    # (1 + 1 + 9 + 0) / 4 = 11 / 4: signs must not cancel out
    assert result == pytest.approx(2.75)


def test_mean_squared_error_with_perfect_prediction_returns_zero() -> None:
    y_true = [1.5, -2.0, 3.0]

    result = mean_squared_error(y_true, y_true)

    assert result == 0.0


def test_mean_squared_error_accepts_integer_lists() -> None:
    y_true = [1, 2]
    y_pred = [3, 2]

    result = mean_squared_error(y_true, y_pred)

    # (2^2 + 0^2) / 2 = 2
    assert result == pytest.approx(2.0)


# --- mean_squared_error: reference and properties -----------------------------


def test_mean_squared_error_matches_sklearn(
    noisy_regression_targets: tuple[FloatArray, FloatArray],
) -> None:
    y_true, y_pred = noisy_regression_targets

    result = mean_squared_error(y_true, y_pred)

    assert result == pytest.approx(sk_metrics.mean_squared_error(y_true, y_pred))


@given(target_pairs)
def test_mean_squared_error_is_never_negative(
    pair: tuple[FloatArray, FloatArray],
) -> None:
    y_true, y_pred = pair

    result = mean_squared_error(y_true, y_pred)

    assert result >= 0.0


@given(target_pairs)
def test_mean_squared_error_is_symmetric(pair: tuple[FloatArray, FloatArray]) -> None:
    y_true, y_pred = pair

    forward = mean_squared_error(y_true, y_pred)
    backward = mean_squared_error(y_pred, y_true)

    assert forward == backward


@given(targets)
def test_mean_squared_error_of_target_with_itself_is_zero(y: FloatArray) -> None:
    result = mean_squared_error(y, y)

    assert result == 0.0


# --- r2_score: known answers --------------------------------------------------


def test_r2_score_with_perfect_prediction_returns_one() -> None:
    y_true = [1.0, 2.0, 3.0]

    result = r2_score(y_true, y_true)

    assert result == 1.0


def test_r2_score_with_mean_prediction_returns_zero() -> None:
    y_true = [1.0, 2.0, 3.0]
    y_pred = [2.0, 2.0, 2.0]  # always the mean of y_true

    result = r2_score(y_true, y_pred)

    # SS_res = 1 + 0 + 1 = 2, SS_tot = 1 + 0 + 1 = 2, R^2 = 1 - 2/2 = 0
    assert result == pytest.approx(0.0)


def test_r2_score_with_partial_fit_returns_fraction_explained() -> None:
    y_true = [1.0, 2.0, 3.0]
    y_pred = [1.0, 2.0, 4.0]

    result = r2_score(y_true, y_pred)

    # SS_res = 0 + 0 + 1 = 1, SS_tot = 2, R^2 = 1 - 1/2 = 0.5
    assert result == pytest.approx(0.5)


def test_r2_score_worse_than_mean_returns_negative() -> None:
    y_true = [1.0, 2.0, 3.0]
    y_pred = [3.0, 2.0, 1.0]

    result = r2_score(y_true, y_pred)

    # SS_res = 4 + 0 + 4 = 8, SS_tot = 2, R^2 = 1 - 8/2 = -3
    assert result == pytest.approx(-3.0)


def test_r2_score_with_constant_target_and_perfect_prediction_returns_one() -> None:
    y_true = [2.0, 2.0]

    result = r2_score(y_true, y_true)

    # SS_tot = 0, so the formula is undefined; the convention is 1.0
    assert result == 1.0


def test_r2_score_with_constant_target_and_wrong_prediction_returns_zero() -> None:
    y_true = [2.0, 2.0]
    y_pred = [1.0, 3.0]

    result = r2_score(y_true, y_pred)

    # SS_tot = 0, so the formula is undefined; the convention is 0.0
    assert result == 0.0


# --- r2_score: reference and properties ---------------------------------------


def test_r2_score_matches_sklearn(
    noisy_regression_targets: tuple[FloatArray, FloatArray],
) -> None:
    y_true, y_pred = noisy_regression_targets

    result = r2_score(y_true, y_pred)

    assert result == pytest.approx(sk_metrics.r2_score(y_true, y_pred))


@pytest.mark.parametrize(
    "y_pred",
    [pytest.param([2.0, 2.0], id="perfect"), pytest.param([1.0, 3.0], id="wrong")],
)
def test_r2_score_with_constant_target_matches_sklearn(y_pred: list[float]) -> None:
    y_true = [2.0, 2.0]

    result = r2_score(y_true, y_pred)

    assert result == sk_metrics.r2_score(y_true, y_pred)


@given(target_pairs)
def test_r2_score_is_never_above_one(pair: tuple[FloatArray, FloatArray]) -> None:
    y_true, y_pred = pair

    result = r2_score(y_true, y_pred)

    assert result <= 1.0


@given(targets)
def test_r2_score_of_target_with_itself_is_one(y: FloatArray) -> None:
    result = r2_score(y, y)

    assert result == 1.0


# --- regression metrics: invalid input ----------------------------------------

RegressionMetric = Callable[[ArrayLike, ArrayLike], float]

regression_metrics = pytest.mark.parametrize(
    "metric",
    [
        pytest.param(mean_squared_error, id="mse"),
        pytest.param(r2_score, id="r2"),
    ],
)


@regression_metrics
def test_regression_metric_with_different_lengths_raises_value_error(
    metric: RegressionMetric,
) -> None:
    y_true = [1.0, 2.0, 3.0]
    y_pred = [1.0, 2.0]

    with pytest.raises(
        ValueError,
        match=r"^y_true and y_pred have different shapes: \(3,\) != \(2,\)\.$",
    ):
        metric(y_true, y_pred)


@regression_metrics
def test_regression_metric_with_nan_raises_value_error(
    metric: RegressionMetric,
) -> None:
    y_true = [1.0, np.nan]
    y_pred = [1.0, 2.0]

    with pytest.raises(ValueError, match="NaN or infinite"):
        metric(y_true, y_pred)


@regression_metrics
def test_regression_metric_with_2d_input_raises_value_error(
    metric: RegressionMetric,
) -> None:
    y_true = [[1.0], [2.0]]
    y_pred = [[1.0], [2.0]]

    with pytest.raises(ValueError, match="Expected a 1D array"):
        metric(y_true, y_pred)


@regression_metrics
def test_regression_metric_with_empty_input_raises_value_error(
    metric: RegressionMetric,
) -> None:
    with pytest.raises(ValueError, match="0 samples"):
        metric([], [])


# --- accuracy_score: known answers --------------------------------------------


def test_accuracy_score_with_string_labels_returns_fraction_correct() -> None:
    y_true = ["a", "b", "b", "c", "a"]
    y_pred = ["a", "b", "c", "c", "b"]

    result = accuracy_score(y_true, y_pred)

    # matches at positions 0, 1, 3 -> 3 / 5
    assert result == pytest.approx(0.6)


def test_accuracy_score_with_all_correct_returns_one() -> None:
    y_true = [0, 1, 1]

    result = accuracy_score(y_true, y_true)

    assert result == 1.0


def test_accuracy_score_with_all_wrong_returns_zero() -> None:
    y_true = [0, 1, 1]
    y_pred = [1, 0, 0]

    result = accuracy_score(y_true, y_pred)

    assert result == 0.0


def test_accuracy_score_with_single_sample_is_accepted() -> None:
    result = accuracy_score([1], [1])

    assert result == 1.0


# --- accuracy_score: reference and properties ---------------------------------


def test_accuracy_score_matches_sklearn() -> None:
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 3, size=50)
    y_pred = rng.integers(0, 3, size=50)

    result = accuracy_score(y_true, y_pred)

    assert result == pytest.approx(sk_metrics.accuracy_score(y_true, y_pred))


@given(label_pairs)
def test_accuracy_score_is_between_zero_and_one(
    pair: tuple[NDArray[np.int64], NDArray[np.int64]],
) -> None:
    y_true, y_pred = pair

    result = accuracy_score(y_true, y_pred)

    assert 0.0 <= result <= 1.0


@given(label_pairs)
def test_accuracy_score_is_symmetric(
    pair: tuple[NDArray[np.int64], NDArray[np.int64]],
) -> None:
    y_true, y_pred = pair

    forward = accuracy_score(y_true, y_pred)
    backward = accuracy_score(y_pred, y_true)

    assert forward == backward


# --- accuracy_score: invalid input --------------------------------------------


def test_accuracy_score_with_different_lengths_raises_value_error() -> None:
    y_true = [1, 2]
    y_pred = [1]

    with pytest.raises(
        ValueError,
        match=r"^y_true and y_pred must be 1D with the same shape, "
        r"got \(2,\) and \(1,\)\.$",
    ):
        accuracy_score(y_true, y_pred)


def test_accuracy_score_with_2d_labels_raises_value_error() -> None:
    y_true = [[1], [2]]
    y_pred = [[1], [2]]

    with pytest.raises(
        ValueError,
        match=r"^y_true and y_pred must be 1D with the same shape, "
        r"got \(2, 1\) and \(2, 1\)\.$",
    ):
        accuracy_score(y_true, y_pred)


def test_accuracy_score_with_empty_input_raises_value_error() -> None:
    with pytest.raises(
        ValueError, match=r"^y_true contains 0 samples; at least 1 is required\.$"
    ):
        accuracy_score([], [])


# --- log_loss: known answers --------------------------------------------------


def test_log_loss_with_uniform_probabilities_is_log_of_class_count() -> None:
    y_proba = np.full((3, 3), 1 / 3)

    result = log_loss([0, 1, 2], y_proba)

    # Every sample gives its true class 1/3: -log(1/3) = log(3).
    assert result == pytest.approx(np.log(3), rel=1e-12)


def test_log_loss_averages_the_log_probability_of_each_true_class() -> None:
    y_proba = [[0.8, 0.2], [0.4, 0.6], [0.1, 0.9]]

    result = log_loss([0, 1, 0], y_proba)

    # The true classes get 0.8, 0.6 and 0.1.
    expected = -(np.log(0.8) + np.log(0.6) + np.log(0.1)) / 3
    assert result == pytest.approx(expected, rel=1e-12)


def test_log_loss_with_1d_probabilities_uses_them_for_the_larger_label() -> None:
    # 0.9 is the probability of "dog", the larger of the two labels.
    result = log_loss(["dog", "cat"], [0.9, 0.3])

    expected = -(np.log(0.9) + np.log(0.7)) / 2
    assert result == pytest.approx(expected, rel=1e-12)


def test_log_loss_orders_columns_by_sorted_label() -> None:
    y_proba = [[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]]

    result = log_loss([10, 30], y_proba, labels=[30, 20, 10])

    expected = -(np.log(0.7) + np.log(0.8)) / 2
    assert result == pytest.approx(expected, rel=1e-12)


def test_log_loss_with_labels_allows_classes_missing_from_y_true() -> None:
    y_proba = [[0.2, 0.5, 0.3], [0.1, 0.6, 0.3]]

    result = log_loss([1, 1], y_proba, labels=[2, 0, 1])

    # labels are sorted to [0, 1, 2], so label 1 is the middle column.
    expected = -(np.log(0.5) + np.log(0.6)) / 2
    assert result == pytest.approx(expected, rel=1e-12)


def test_log_loss_clips_a_zero_probability_to_a_finite_loss() -> None:
    result = log_loss([0, 1], [[1.0, 0.0], [1.0, 0.0]])

    eps = np.finfo(np.float64).eps
    # The first sample is clipped to 1 - eps, the second to eps.
    expected = -(np.log(1 - eps) + np.log(eps)) / 2
    assert result == pytest.approx(expected, rel=1e-12)


def test_log_loss_accepts_rows_off_by_rounding_noise() -> None:
    y_proba = [[0.3, 0.7 + 1e-10]]

    result = log_loss([1], y_proba, labels=[0, 1])

    assert result == pytest.approx(-np.log(0.7 + 1e-10), rel=1e-12)


def test_log_loss_row_sum_tolerance_is_absolute_and_about_1_5e_8() -> None:
    # The tolerance is sqrt(eps) ~ 1.49e-8, absolute (rtol=0): 1.2e-8 is
    # accepted, 1e-6 is not, although NumPy's default rtol=1e-5 would accept it.
    log_loss([1], [[0.3, 0.7 + 1.2e-8]], labels=[0, 1])

    with pytest.raises(ValueError, match=r"^The rows of y_proba must sum to 1\.$"):
        log_loss([1], [[0.3, 0.7 + 1e-6]], labels=[0, 1])


def test_log_loss_clips_a_certain_correct_prediction_below_one() -> None:
    eps = np.finfo(np.float64).eps

    result = log_loss([0, 1], [[1.0, 0.0], [0.0, 1.0]])

    # Both probabilities are clipped to 1 - eps, so the loss is tiny but not 0.
    assert result == pytest.approx(-np.log(1 - eps), rel=1e-12)
    assert result > 0.0


# --- log_loss: reference and properties ---------------------------------------


probability_rows = st.integers(min_value=1, max_value=20).flatmap(
    lambda n: st.tuples(
        hnp.arrays(np.int64, n, elements=st.integers(0, 2)),
        hnp.arrays(
            np.float64, (n, 3), elements=st.floats(min_value=1e-3, max_value=1.0)
        ),
    )
)


@pytest.mark.parametrize("n_classes", [2, 3, 5])
def test_log_loss_matches_sklearn(n_classes: int) -> None:
    rng = np.random.default_rng(n_classes)
    y_true = rng.integers(0, n_classes, size=40)
    y_proba = rng.dirichlet(np.ones(n_classes), size=40)

    result = log_loss(y_true, y_proba, labels=np.arange(n_classes))

    expected = sk_metrics.log_loss(y_true, y_proba, labels=np.arange(n_classes))
    assert result == pytest.approx(expected, rel=1e-12)


def test_log_loss_with_1d_probabilities_matches_sklearn() -> None:
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, size=40)
    y_proba = rng.uniform(size=40)

    result = log_loss(y_true, y_proba)

    assert result == pytest.approx(sk_metrics.log_loss(y_true, y_proba), rel=1e-12)


@given(probability_rows)
def test_log_loss_is_non_negative_and_matches_sklearn(
    pair: tuple[NDArray[np.int64], FloatArray],
) -> None:
    y_true, weights = pair
    y_proba = weights / weights.sum(axis=1, keepdims=True)

    result = log_loss(y_true, y_proba, labels=[0, 1, 2])

    assert result >= 0.0
    expected = sk_metrics.log_loss(y_true, y_proba, labels=[0, 1, 2])
    assert result == pytest.approx(expected, rel=1e-9)


def test_log_loss_does_not_modify_its_inputs() -> None:
    y_true = np.array([0, 1])
    y_proba = np.array([[1.0, 0.0], [0.5, 0.5]])

    log_loss(y_true, y_proba)

    np.testing.assert_array_equal(y_true, [0, 1])
    np.testing.assert_array_equal(y_proba, [[1.0, 0.0], [0.5, 0.5]])


# --- log_loss: invalid input --------------------------------------------------


@pytest.mark.parametrize(
    ("y_true", "y_proba", "labels", "message"),
    [
        pytest.param(
            [[0], [1]],
            [[0.5, 0.5], [0.5, 0.5]],
            None,
            r"y_true must be 1D, got shape (2, 1).",
            id="2d-y-true",
        ),
        pytest.param(
            [],
            [],
            None,
            "y_true contains 0 samples; at least 1 is required.",
            id="empty",
        ),
        pytest.param(
            [0, np.nan],
            [[0.5, 0.5], [0.5, 0.5]],
            None,
            "y contains NaN or infinite values.",
            id="nan-label",
        ),
        pytest.param(
            [1, 1],
            [[0.5, 0.5], [0.5, 0.5]],
            None,
            "log_loss needs at least 2 classes, got [1]. Pass every class with "
            "the labels argument.",
            id="single-class",
        ),
        pytest.param(
            [0, 3],
            [[0.5, 0.5], [0.5, 0.5]],
            [0, 1],
            "y_true contains labels not in labels: [3].",
            id="label-not-in-labels",
        ),
        pytest.param(
            [0, 1, 2],
            [0.5, 0.5, 0.5],
            None,
            "A 1D y_proba is only allowed for 2 classes, got 3.",
            id="1d-proba-for-three-classes",
        ),
        pytest.param(
            [0, 1],
            [[0.2, 0.3, 0.5], [0.2, 0.3, 0.5]],
            None,
            "y_proba must have shape (2, 2), one row per sample and one column "
            "per class, got (2, 3).",
            id="too-many-columns",
        ),
        pytest.param(
            [0, 1],
            [[0.5, 0.5]],
            None,
            "y_proba must have shape (2, 2), one row per sample and one column "
            "per class, got (1, 2).",
            id="too-few-rows",
        ),
        pytest.param(
            [0, 1],
            [[1.5, -0.5], [0.5, 0.5]],
            None,
            "y_proba values must lie in [0, 1].",
            id="outside-unit-interval",
        ),
        pytest.param(
            [0, 1, 2],
            [[-0.1, 0.6, 0.5], [0.2, 0.3, 0.5], [0.2, 0.3, 0.5]],
            None,
            "y_proba values must lie in [0, 1].",
            id="negative-value-in-a-row-summing-to-one",
        ),
        pytest.param(
            [0, 1],
            [[1.5, 0.0], [0.5, 0.5]],
            None,
            "y_proba values must lie in [0, 1].",
            id="value-above-one-without-negatives",
        ),
        pytest.param(
            [0, 1],
            [[0.5, 0.4], [0.5, 0.5]],
            None,
            "The rows of y_proba must sum to 1.",
            id="rows-do-not-sum-to-one",
        ),
        pytest.param(
            [0, 1],
            [[np.nan, 0.5], [0.5, 0.5]],
            None,
            "Input contains NaN or infinite values.",
            id="nan-probability",
        ),
    ],
)
def test_log_loss_with_invalid_input_raises_value_error(
    y_true: ArrayLike, y_proba: ArrayLike, labels: ArrayLike | None, message: str
) -> None:
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        log_loss(y_true, y_proba, labels=labels)
