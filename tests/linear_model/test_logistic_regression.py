"""Tests for mlfs.linear_model.LogisticRegression."""

import re
import sys
from collections.abc import Callable

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from scipy.optimize import approx_fprime
from sklearn.linear_model import LogisticRegression as SklearnLogisticRegression

from mlfs._typing import FloatArray
from mlfs.exceptions import ConvergenceWarning, NotFittedError
from mlfs.linear_model import LogisticRegression
from mlfs.linear_model._logistic_regression import (
    _batch_gradient,
    _gradient,
    _loss_and_gradient,
    _sigmoid,
    _softmax,
    _softmax_gradient,
    _softmax_loss_and_gradient,
)
from mlfs.metrics import log_loss
from mlfs.utils._optimize import gradient_descent
from mlfs.utils.estimator_checks import check_estimator

# --- Contract ---------------------------------------------------------------

# check_estimator fits both two and three classes. Its two-class data is
# linearly separable, and pytest turns a ConvergenceWarning into an error. So
# every combination keeps alpha > 0, and gradient descent gets enough
# iterations: this data needs about 1400 steps, more than max_iter=1000.


@pytest.mark.parametrize(
    "estimator",
    [
        LogisticRegression(),
        LogisticRegression(fit_intercept=False),
        LogisticRegression(alpha=10.0),
        LogisticRegression(solver="gradient_descent", max_iter=10_000),
        LogisticRegression(
            solver="gradient_descent", fit_intercept=False, max_iter=10_000
        ),
        LogisticRegression(solver="gradient_descent", alpha=10.0),
        LogisticRegression(solver="gradient_descent", learning_rate=0.5),
        LogisticRegression(solver="sgd", batch_size=8),
        LogisticRegression(solver="sgd", batch_size=8, fit_intercept=False),
        LogisticRegression(solver="sgd"),
    ],
    ids=[
        "lbfgs",
        "lbfgs-no-intercept",
        "lbfgs-strong-penalty",
        "gd",
        "gd-no-intercept",
        "gd-strong-penalty",
        "gd-large-learning-rate",
        "sgd",
        "sgd-no-intercept",
        "sgd-full-batch",
    ],
)
def test_logistic_regression_satisfies_estimator_contract(
    estimator: LogisticRegression,
) -> None:
    check_estimator(estimator)


# Parts of the contract that depend on the number of classes are also checked
# here with string labels and both settings of fit_intercept.


def _three_class_data() -> tuple[np.ndarray, np.ndarray]:
    """Return a seeded, overlapping three-class dataset with string labels."""
    rng = np.random.default_rng(4)
    X = rng.normal(size=(150, 3))
    scores = X @ np.array([[1.5, -1.0, 0.0], [-1.0, 0.5, 1.0], [0.0, 1.0, -1.5]])
    # Adding Gumbel noise and taking the argmax samples from the softmax.
    y = np.array(["ant", "bee", "cat"])[
        np.argmax(scores + rng.gumbel(size=scores.shape), axis=1)
    ]
    return X, y


@pytest.mark.parametrize("fit_intercept", [True, False], ids=["intercept", "no-int"])
def test_multiclass_fit_returns_self_without_modifying_inputs_or_params(
    fit_intercept: bool,
) -> None:
    X, y = _three_class_data()
    X_before, y_before = X.copy(), y.copy()
    model = LogisticRegression(fit_intercept=fit_intercept)
    params_before = model.get_params()

    returned = model.fit(X, y)

    assert returned is model
    assert model.get_params() == params_before
    np.testing.assert_array_equal(X, X_before)
    np.testing.assert_array_equal(y, y_before)


def test_multiclass_fit_on_lists_gives_the_same_model_as_on_arrays() -> None:
    X, y = _three_class_data()

    from_arrays = LogisticRegression().fit(X, y)
    from_lists = LogisticRegression().fit(X.tolist(), y.tolist())

    np.testing.assert_array_equal(from_lists.coef_, from_arrays.coef_)
    np.testing.assert_array_equal(from_lists.intercept_, from_arrays.intercept_)


def test_multiclass_fit_with_nan_in_x_raises_value_error() -> None:
    with pytest.raises(ValueError, match="NaN"):
        LogisticRegression().fit([[1.0], [np.nan], [3.0]], [0, 1, 2])


# --- Sigmoid ----------------------------------------------------------------


def test_sigmoid_at_zero_is_one_half() -> None:
    z = np.array([0.0])

    sigma = _sigmoid(z)

    # e^0 = 1, so sigma(0) = 1 / (1 + 1) = 0.5.
    np.testing.assert_allclose(sigma, [0.5])


def test_sigmoid_at_log_three_is_three_quarters() -> None:
    z = np.array([np.log(3.0)])

    sigma = _sigmoid(z)

    # e^{-ln 3} = 1/3, so sigma = 1 / (1 + 1/3) = 3/4.
    np.testing.assert_allclose(sigma, [0.75])


@pytest.mark.parametrize("z", [0.5, 1.0, 4.0])
def test_sigmoid_is_symmetric(z: float) -> None:
    sigma_positive = _sigmoid(np.array([z]))
    sigma_negative = _sigmoid(np.array([-z]))

    # Property: sigma(-z) = 1 - sigma(z).
    np.testing.assert_allclose(sigma_negative, 1 - sigma_positive)


def test_sigmoid_at_extreme_inputs_saturates_without_warnings() -> None:
    z = np.array([-1000.0, 1000.0])

    # pytest is configured with filterwarnings = ["error"], so any overflow
    # RuntimeWarning raised here would already fail the test.
    sigma = _sigmoid(z)

    # atol is needed because assert_allclose's default is relative: it would
    # reject any tiny result when comparing with an exact 0.
    np.testing.assert_allclose(sigma, [0.0, 1.0], atol=1e-300)


# --- Softmax ----------------------------------------------------------------


def test_softmax_with_equal_scores_gives_uniform_probabilities() -> None:
    Z = np.zeros((1, 3))

    P = _softmax(Z)

    # Every exponential is 1, so each class gets 1 / 3.
    np.testing.assert_allclose(P, [[1 / 3, 1 / 3, 1 / 3]])


def test_softmax_normalizes_each_row_separately() -> None:
    Z = np.log([[1.0, 2.0, 3.0], [5.0, 4.0, 1.0]])

    P = _softmax(Z)

    # e^{ln a} = a, so each row is a / sum(a): the sums are 6 and 10.
    np.testing.assert_allclose(P, [[1 / 6, 2 / 6, 3 / 6], [0.5, 0.4, 0.1]])


def test_softmax_with_two_classes_is_the_sigmoid_of_the_score_difference() -> None:
    Z = np.array([[0.0, np.log(3.0)]])

    P = _softmax(Z)

    # sigmoid(ln 3) = 3 / 4 for the second class, 1 / 4 for the first.
    np.testing.assert_allclose(P, [[0.25, 0.75]])


@pytest.mark.parametrize("shift", [-1000.0, -3.0, 5.0, 1000.0])
def test_softmax_is_unchanged_by_adding_a_constant_to_a_row(shift: float) -> None:
    Z = np.log([[1.0, 2.0, 3.0]]) + shift

    P = _softmax(Z)

    # The factor e^shift cancels between numerator and denominator. Rounding
    # z + 1000 loses about 1e-13 of relative precision, within the default rtol.
    np.testing.assert_allclose(P, [[1 / 6, 2 / 6, 3 / 6]])


def test_softmax_at_extreme_scores_saturates_without_warnings() -> None:
    Z = np.array([[1000.0, 0.0, -1000.0]])

    # pytest turns any overflow or invalid-value RuntimeWarning into an error.
    P = _softmax(Z)

    np.testing.assert_allclose(P, [[1.0, 0.0, 0.0]], atol=1e-300)


def test_softmax_shifts_each_row_by_its_own_maximum() -> None:
    # Shifting by the largest score of the whole array would push the second
    # row to exp(-2000) = 0 in both columns, and 0 / 0 is NaN.
    Z = np.array([[1000.0, 0.0], [-1000.0, -1001.0]])

    P = _softmax(Z)

    # second row: scores differ by 1, so P = (1, e^-1) / (1 + e^-1)
    second = np.array([1.0, np.exp(-1.0)]) / (1.0 + np.exp(-1.0))
    np.testing.assert_allclose(P, [[1.0, 0.0], second], atol=1e-300)


def test_softmax_does_not_modify_its_input() -> None:
    Z = np.array([[1.0, 2.0, 3.0]])

    _softmax(Z)

    np.testing.assert_array_equal(Z, [[1.0, 2.0, 3.0]])


# --- Gradient ---------------------------------------------------------------


def test_gradient_at_zero_params_without_penalty() -> None:
    X = np.array([[1.0], [-1.0]])
    y = np.array([1.0, 0.0])
    params = np.array([0.0, 0.0])

    grad = _gradient(params, X, y, alpha=0.0, fit_intercept=True)

    # p = 0.5 everywhere, so p - y = [-0.5, 0.5];
    # d/dw = (1*(-0.5) + (-1)*0.5) / 2 = -0.5;  d/db = (-0.5 + 0.5) / 2 = 0.
    np.testing.assert_allclose(grad, [-0.5, 0.0], atol=1e-12)


def test_gradient_penalizes_the_weight_but_not_the_intercept() -> None:
    X = np.array([[2.0]])
    y = np.array([1.0])
    params = np.array([1.0, -2.0])

    grad = _gradient(params, X, y, alpha=3.0, fit_intercept=True)

    # p = 0.5, so p - y = [-0.5];
    # d/dw = 2*(-0.5) + 3*1= -1 + 3 = 2;  d/db = -0.5 = -0.5.
    np.testing.assert_allclose(grad, [2.0, -0.5], atol=1e-12)


def test_gradient_without_intercept_returns_only_weight_gradient() -> None:
    X = np.array([[1.0], [-1.0]])
    y = np.array([1.0, 0.0])
    params = np.array([0.0])

    grad = _gradient(params, X, y, alpha=0.0, fit_intercept=False)

    # Same data as the first test: p - y = [-0.5, 0.5] and
    # d/dw = (1*(-0.5) + (-1)*0.5) / 2 = -0.5. There is no intercept entry,
    # so the result has shape (1,), not (2,).
    np.testing.assert_allclose(grad, [-0.5])


# --- Softmax gradient -------------------------------------------------------

# Two samples, two features, three classes. At zero parameters every p = 1/3,
# so P - Y = [[-2/3, 1/3, 1/3], [1/3, 1/3, -2/3]] and (P - Y)^T X has the rows
# [-2, 2], [1, 2] and [1, -4], which are then divided by n = 2.
_X_TWO = np.array([[3.0, 0.0], [0.0, 6.0]])
_Y_TWO = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def test_softmax_gradient_lays_out_weights_then_intercept_for_each_class() -> None:
    gradient = _softmax_gradient(
        np.zeros(9), _X_TWO, _Y_TWO, alpha=0.0, fit_intercept=True
    )

    # The columns of P - Y sum to -1/3, 2/3 and -1/3; divided by n = 2 these
    # are the intercept entries, the last one of each class.
    expected = [-1.0, 1.0, -1 / 6, 0.5, 1.0, 1 / 3, 0.5, -2.0, -1 / 6]
    np.testing.assert_allclose(gradient, expected)


def test_softmax_gradient_without_intercept_returns_only_weight_gradient() -> None:
    gradient = _softmax_gradient(
        np.zeros(6), _X_TWO, _Y_TWO, alpha=0.0, fit_intercept=False
    )

    np.testing.assert_allclose(gradient, [-1.0, 1.0, 0.5, 1.0, 0.5, -2.0])


@pytest.mark.parametrize(
    ("params", "X"),
    [
        ([0.0, 0.0, np.log(2.0), 0.0, np.log(3.0), 0.0], [[1.0]]),
        ([0.0, 0.0, 0.0, np.log(2.0), 0.0, np.log(3.0)], [[0.0]]),
    ],
    ids=["from-weights", "from-intercepts"],
)
def test_softmax_gradient_uses_the_probabilities_of_the_current_parameters(
    params: list[float], X: list[list[float]]
) -> None:
    Y = np.array([[0.0, 1.0, 0.0]])

    gradient = _softmax_gradient(
        np.array(params), np.array(X), Y, alpha=0.0, fit_intercept=True
    )

    # Both cases give the scores ln [1, 2, 3], so P = [1/6, 2/6, 3/6] and
    # P - Y = [1/6, -4/6, 3/6]. The weight entries are that times x.
    x = X[0][0]
    expected = [x / 6, 1 / 6, -4 * x / 6, -4 / 6, 3 * x / 6, 3 / 6]
    np.testing.assert_allclose(gradient, expected, atol=1e-12)


def test_softmax_gradient_penalizes_the_weights_but_not_the_intercepts() -> None:
    params = np.array([1.0, 5.0, 2.0, 5.0, 3.0, 5.0])  # w = 1, 2, 3; b = 5
    Y = np.array([[1.0, 0.0, 0.0]])

    gradient = _softmax_gradient(
        params, np.array([[0.0]]), Y, alpha=3.0, fit_intercept=True
    )

    # x = 0 and equal intercepts give P = 1/3. The data term of the weights is
    # then 0, leaving alpha * w = [3, 6, 9]; the intercepts get P - Y only.
    np.testing.assert_allclose(gradient, [3.0, -2 / 3, 6.0, 1 / 3, 9.0, 1 / 3])


def test_softmax_gradient_with_two_classes_matches_binary_with_half_alpha() -> None:
    X = np.random.default_rng(2).normal(size=(10, 2))
    y = np.array([0.0, 1.0] * 5)
    binary = np.array([0.7, -1.2, 0.4])  # w1, w2, b

    gradient = _softmax_gradient(
        np.concatenate([-binary / 2, binary / 2]),
        X,
        np.column_stack([1 - y, y]),
        alpha=3.0,
        fit_intercept=True,
    )

    # With rows -theta/2 and +theta/2 the score difference is the binary score,
    # and 3 * (w / 2) equals the binary penalty 1.5 * w. So the second class
    # gets the binary gradient (tested above) and the first class its negation.
    expected = _gradient(binary, X, y, alpha=1.5, fit_intercept=True)
    np.testing.assert_allclose(gradient, np.concatenate([-expected, expected]))


# --- Losses -----------------------------------------------------------------


def test_loss_is_the_log_loss_plus_the_penalty_on_the_weight_only() -> None:
    X = np.array([[2.0], [0.0]])
    y = np.array([1.0, 0.0])
    params = np.array([np.log(3.0), -np.log(3.0)])  # w, b

    loss, _ = _loss_and_gradient(params, X, y, alpha=2.0, fit_intercept=True)

    # The scores are [ln 3, -ln 3], so P(y = 1) = [3/4, 1/4]. The penalty is
    # alpha / (2n) * w^2 = 2 / 4 * (ln 3)^2.
    expected = log_loss([1, 0], [0.75, 0.25]) + np.log(3.0) ** 2 / 2
    np.testing.assert_allclose(loss, expected)


def test_softmax_loss_is_the_log_loss_plus_the_penalty_on_the_weights_only() -> None:
    params = np.array([0.0, 5.0, np.log(2.0), 5.0, np.log(3.0), 5.0])  # w, b
    Y = np.array([[0.0, 1.0, 0.0]])

    loss, _ = _softmax_loss_and_gradient(
        params, np.array([[1.0]]), Y, alpha=2.0, fit_intercept=True
    )

    # Equal intercepts cancel, so P = [1/6, 2/6, 3/6]. With n = 1 and alpha = 2
    # the penalty is the plain sum of the squared weights.
    proba = [[1 / 6, 2 / 6, 3 / 6]]
    penalty = np.log(2.0) ** 2 + np.log(3.0) ** 2
    expected = log_loss([1], proba, labels=[0, 1, 2]) + penalty
    np.testing.assert_allclose(loss, expected)


@pytest.mark.parametrize(
    ("y", "expected"),
    [([0.0, 1.0], 1000.0), ([1.0, 0.0], 0.0)],
    ids=["confidently-wrong", "confidently-right"],
)
def test_loss_at_extreme_scores_is_finite(y: list[float], expected: float) -> None:
    X = np.array([[1000.0], [-1000.0]])

    loss, _ = _loss_and_gradient(
        np.array([1.0]), X, np.array(y), alpha=0.0, fit_intercept=False
    )

    # log(1 + e^1000) = 1000 and log(1 + e^-1000) = 0 in float64.
    np.testing.assert_allclose(loss, expected)


def test_loss_of_a_confident_correct_prediction_keeps_its_precision() -> None:
    loss, _ = _loss_and_gradient(
        np.array([40.0]),
        np.array([[1.0]]),
        np.array([1.0]),
        alpha=0.0,
        fit_intercept=False,
    )

    # log(1 + e^-40) = e^-40 to float64 precision. Computing it as
    # log(1 + e^40) - 40 would give exactly 0.
    np.testing.assert_allclose(loss, np.exp(-40.0))


@pytest.mark.parametrize(
    ("true_class", "expected"),
    [(0, 0.0), (2, 2000.0)],
    ids=["confidently-right", "confidently-wrong"],
)
def test_softmax_loss_at_extreme_scores_is_finite(
    true_class: int, expected: float
) -> None:
    params = np.array([1000.0, 0.0, -1000.0])  # one weight per class
    Y = np.eye(3)[[true_class]]

    loss, _ = _softmax_loss_and_gradient(
        params, np.array([[1.0]]), Y, alpha=0.0, fit_intercept=False
    )

    # The loss is the gap between the largest score and the true one.
    np.testing.assert_allclose(loss, expected, atol=1e-300)


def test_softmax_loss_shifts_each_sample_by_its_own_maximum() -> None:
    # One weight per class, no intercept. At x = 1 the scores are
    # (1000, 0, -1000) and the true class is the last: loss 2000. At
    # x = 0.001 they are (1, 0, -1) and the true class is the first: loss
    # log(1 + e^-1 + e^-2). Shifting both samples by 2000, the largest gap
    # overall, would make the second sum exp(-2000) + ... = 0, and log(0).
    params = np.array([1000.0, 0.0, -1000.0])
    X = np.array([[1.0], [0.001]])
    Y = np.eye(3)[[2, 0]]

    loss, _ = _softmax_loss_and_gradient(params, X, Y, alpha=0.0, fit_intercept=False)

    second = np.log(1.0 + np.exp(-1.0) + np.exp(-2.0))
    np.testing.assert_allclose(loss, (2000.0 + second) / 2)


@pytest.mark.parametrize("fit_intercept", [True, False], ids=["intercept", "no-int"])
@pytest.mark.parametrize(
    ("function", "targets"),
    [
        (_loss_and_gradient, np.array([0.0, 1.0, 1.0, 0.0, 1.0])),
        (_softmax_loss_and_gradient, np.eye(3)[[0, 1, 2, 2, 0]]),
    ],
    ids=["binary", "softmax"],
)
def test_gradient_matches_finite_differences_of_the_loss(
    function: Callable[..., tuple[float, FloatArray]],
    targets: FloatArray,
    fit_intercept: bool,
) -> None:
    rng = np.random.default_rng(6)
    X = rng.normal(size=(5, 2))
    n_rows = 1 if targets.ndim == 1 else targets.shape[1]
    params = rng.normal(size=n_rows * (2 + fit_intercept))
    kwargs = {"alpha": 0.7, "fit_intercept": fit_intercept}

    _, gradient = function(params, X, targets, **kwargs)
    numeric = approx_fprime(params, lambda t: function(t, X, targets, **kwargs)[0])

    # Forward differences with a step of about 1.5e-8 are good to about 1e-7.
    np.testing.assert_allclose(gradient, numeric, rtol=0, atol=1e-6)


# --- Label encoding ---------------------------------------------------------


def test_fit_with_a_single_class_raises_value_error() -> None:
    with pytest.raises(ValueError, match=r"at least 2 distinct labels.*got 1: \[1\]"):
        LogisticRegression().fit([[0.0], [1.0], [2.0]], [1, 1, 1])


@pytest.mark.parametrize("bad", [np.nan, np.inf], ids=["nan", "inf"])
def test_fit_with_non_finite_float_label_raises_value_error(bad: float) -> None:
    with pytest.raises(ValueError, match=r"^y contains NaN or infinite values\.$"):
        LogisticRegression().fit([[0.0], [1.0], [2.0]], [0.0, 1.0, bad])


# --- Known answers ----------------------------------------------------------


def test_fit_with_identical_samples_and_balanced_labels_keeps_zero_parameters() -> None:
    X = [[1.0], [1.0]]
    y = [0, 1]

    model = LogisticRegression(alpha=0.0).fit(X, y)

    # At w = b = 0 every p = 0.5, so p - y = [0.5, -0.5] and both gradients
    # are 0: the start is already optimal and no step is taken.
    np.testing.assert_allclose(model.coef_, [[0.0]], atol=1e-12)
    np.testing.assert_allclose(model.intercept_, [0.0], atol=1e-12)
    assert model.n_iter_ == 0


def test_fit_one_step_moves_parameters_along_negative_gradient() -> None:
    X = [[1.0], [-1.0]]
    y = [1, 0]
    model = LogisticRegression(
        alpha=0.0, solver="gradient_descent", learning_rate=0.1, max_iter=1
    )

    with pytest.warns(ConvergenceWarning, match="did not converge"):
        model.fit(X, y)

    # Gradient at 0 is [-0.5, 0] (see the gradient tests), so one step of
    # size 0.1 gives [0 - 0.1*(-0.5), 0 - 0.1*0] = [0.05, 0].
    np.testing.assert_allclose(model.coef_, [[0.05]])
    np.testing.assert_allclose(model.intercept_, [0.0], atol=1e-12)
    assert model.n_iter_ == 1


def test_fit_one_lbfgs_iteration_takes_a_unit_step_down_the_gradient() -> None:
    model = LogisticRegression(alpha=0.0, max_iter=1)

    with pytest.warns(ConvergenceWarning, match=r"^L-BFGS did not converge"):
        model.fit([[1.0], [-1.0]], [1, 0])

    # With no history the direction is minus the gradient, [0.5, 0], and its
    # norm is below 1, so the first trial step has length 1. It already
    # satisfies the Wolfe conditions: w = 0.5.
    np.testing.assert_allclose(model.coef_, [[0.5]])
    np.testing.assert_allclose(model.intercept_, [0.0], atol=1e-12)
    assert model.n_iter_ == 1


def test_fit_with_string_labels_stores_sorted_classes() -> None:
    model = LogisticRegression().fit([[1.0], [-1.0], [2.0]], ["yes", "no", "yes"])

    np.testing.assert_array_equal(model.classes_, ["no", "yes"])


@pytest.mark.parametrize("fit_intercept", [True, False], ids=["intercept", "no-int"])
def test_fit_on_binary_data_stores_one_row_of_parameters(fit_intercept: bool) -> None:
    X = [[1.0, 2.0], [-1.0, 0.5], [2.0, -1.0]]
    y = [1, 0, 1]

    model = LogisticRegression(fit_intercept=fit_intercept).fit(X, y)

    assert model.coef_.shape == (1, 2)
    assert model.intercept_.shape == (1,)


def test_fit_without_intercept_sets_intercept_to_zero() -> None:
    X = [[1.0, 2.0], [-1.0, 0.5], [2.0, -1.0]]
    y = [1, 0, 1]

    model = LogisticRegression(fit_intercept=False).fit(X, y)

    np.testing.assert_array_equal(model.intercept_, [0.0])


def test_fit_sets_number_of_features() -> None:
    model = LogisticRegression().fit([[1.0, 0.0], [-1.0, 0.5], [0.5, -1.0]], [1, 0, 1])

    assert model.n_features_in_ == 2


def test_fit_with_identical_samples_of_three_classes_predicts_one_third_each() -> None:
    X = [[1.0], [1.0], [1.0]]
    y = [0, 1, 2]

    model = LogisticRegression(alpha=0.0).fit(X, y)

    # At zero parameters every p = 1/3 and each column of P - Y sums to
    # 1/3 + 1/3 - 2/3 = 0: the start is already optimal.
    assert model.n_iter_ == 0
    np.testing.assert_allclose(model.predict_proba([[1.0]]), [[1 / 3, 1 / 3, 1 / 3]])


def test_fit_one_step_with_three_classes_moves_along_negative_gradient() -> None:
    X = [[1.0], [0.0], [-1.0]]
    y = ["a", "b", "c"]
    model = LogisticRegression(
        alpha=0.0, solver="gradient_descent", learning_rate=0.3, max_iter=1
    )

    with pytest.warns(ConvergenceWarning, match="did not converge"):
        model.fit(X, y)

    # At zero, P - Y has -2/3 on the diagonal and 1/3 elsewhere. The weight
    # gradients (P - Y)^T x / 3 are [-1/3, 0, 1/3] and the intercept gradients
    # are 0, so one step of size 0.3 gives w = [0.1, 0, -0.1].
    np.testing.assert_allclose(model.coef_, [[0.1], [0.0], [-0.1]], atol=1e-12)
    np.testing.assert_allclose(model.intercept_, [0.0, 0.0, 0.0], atol=1e-12)


@pytest.mark.parametrize("fit_intercept", [True, False], ids=["intercept", "no-int"])
def test_fit_on_three_classes_stores_one_row_of_parameters_per_class(
    fit_intercept: bool,
) -> None:
    X = [[1.0, 2.0], [-1.0, 0.5], [2.0, -1.0], [0.0, 1.0]]
    y = [0, 1, 2, 0]

    model = LogisticRegression(fit_intercept=fit_intercept).fit(X, y)

    assert model.coef_.shape == (3, 2)
    assert model.intercept_.shape == (3,)
    np.testing.assert_array_equal(model.classes_, [0, 1, 2])


def test_fit_without_intercept_on_three_classes_sets_intercepts_to_zero() -> None:
    X = [[1.0, 2.0], [-1.0, 0.5], [2.0, -1.0]]
    y = [0, 1, 2]

    model = LogisticRegression(fit_intercept=False).fit(X, y)

    np.testing.assert_array_equal(model.intercept_, [0.0, 0.0, 0.0])


# --- Prediction -------------------------------------------------------------


def _model_with_parameters(
    coef: float, intercept: float, classes: list[object]
) -> LogisticRegression:
    """Build a fitted model by hand, so prediction is tested without ``fit``."""
    model = LogisticRegression()
    model.coef_ = np.array([[coef]])
    model.intercept_ = np.array([intercept])
    model.classes_ = np.array(classes)
    model.n_features_in_ = 1
    return model


def test_decision_function_returns_linear_score() -> None:
    model = _model_with_parameters(2.0, -1.0, ["a", "b"])

    z = model.decision_function([[0.0], [0.5], [1.0]])

    # z = 2x - 1.
    np.testing.assert_allclose(z, [-1.0, 0.0, 1.0], atol=1e-12)


def test_predict_proba_returns_sigmoid_of_score_for_both_classes() -> None:
    model = _model_with_parameters(2.0, -1.0, ["a", "b"])

    proba = model.predict_proba([[0.0], [0.5], [1.0]])

    # Scores are [-1, 0, 1]; sigmoid(1) = 1 / (1 + e^-1) = 0.7310585786...,
    # sigmoid(0) = 0.5 and sigmoid(-1) = 1 - sigmoid(1) = 0.2689414214...
    expected = [[0.7310585786, 0.2689414214], [0.5, 0.5], [0.2689414214, 0.7310585786]]
    np.testing.assert_allclose(proba, expected, rtol=1e-9)


def test_predict_proba_at_extreme_scores_saturates_without_warnings() -> None:
    model = _model_with_parameters(1000.0, 0.0, ["a", "b"])

    proba = model.predict_proba([[-1.0], [1.0]])

    np.testing.assert_allclose(proba, [[1.0, 0.0], [0.0, 1.0]], atol=1e-300)


def test_predict_returns_original_labels_and_breaks_ties_to_first_class() -> None:
    model = _model_with_parameters(2.0, -1.0, ["no", "yes"])

    y_pred = model.predict([[0.0], [0.5], [1.0]])

    # Scores are [-1, 0, 1]: negative -> "no", exactly 0 -> classes_[0] = "no",
    # positive -> "yes".
    np.testing.assert_array_equal(y_pred, ["no", "no", "yes"])


@pytest.mark.parametrize("method", ["decision_function", "predict_proba", "predict"])
def test_prediction_before_fit_raises_not_fitted_error(method: str) -> None:
    with pytest.raises(NotFittedError, match="not fitted"):
        getattr(LogisticRegression(), method)([[1.0]])


@pytest.mark.parametrize("method", ["decision_function", "predict_proba", "predict"])
def test_prediction_with_wrong_number_of_features_raises_value_error(
    method: str,
) -> None:
    model = _model_with_parameters(1.0, 0.0, [0, 1])

    with pytest.raises(ValueError, match="X has 2 features"):
        getattr(model, method)([[1.0, 2.0]])


def _three_class_model(coef: list[float], intercept: list[float]) -> LogisticRegression:
    """Build a fitted one-feature model with the classes "a", "b" and "c"."""
    model = LogisticRegression()
    model.coef_ = np.array(coef).reshape(3, 1)
    model.intercept_ = np.array(intercept)
    model.classes_ = np.array(["a", "b", "c"])
    model.n_features_in_ = 1
    return model


def test_decision_function_with_three_classes_returns_one_score_per_class() -> None:
    model = _three_class_model([1.0, 2.0, 3.0], [10.0, 20.0, 30.0])

    z = model.decision_function([[2.0]])

    np.testing.assert_allclose(z, [[12.0, 24.0, 36.0]])


def test_predict_proba_with_three_classes_is_the_softmax_of_the_scores() -> None:
    model = _three_class_model([0.0, np.log(2.0), np.log(3.0)], [0.0, 0.0, 0.0])

    proba = model.predict_proba([[1.0], [-1.0]])

    # x = 1 gives exponentials 1, 2, 3 (sum 6); x = -1 gives 1, 1/2, 1/3
    # (sum 11/6).
    np.testing.assert_allclose(proba, [[1 / 6, 2 / 6, 3 / 6], [6 / 11, 3 / 11, 2 / 11]])


def test_predict_with_three_classes_returns_the_label_with_highest_score() -> None:
    model = _three_class_model([-1.0, 0.0, 1.0], [0.0, 0.5, 0.0])

    y_pred = model.predict([[-2.0], [0.0], [2.0]])

    # Scores are [2, 0.5, -2], [0, 0.5, 0] and [-2, 0.5, 2].
    np.testing.assert_array_equal(y_pred, ["a", "b", "c"])


@pytest.mark.parametrize(
    ("intercept", "expected"),
    [([1.0, 1.0, 1.0], "a"), ([0.0, 1.0, 1.0], "b")],
    ids=["all-tied", "last-two-tied"],
)
def test_predict_with_tied_scores_returns_the_first_tied_class(
    intercept: list[float], expected: str
) -> None:
    model = _three_class_model([0.0, 0.0, 0.0], intercept)

    y_pred = model.predict([[1.0]])

    np.testing.assert_array_equal(y_pred, [expected])


# --- Reference: scikit-learn ------------------------------------------------


def _noisy_binary_data() -> tuple[np.ndarray, np.ndarray]:
    """Return a seeded, non-separable dataset, so the unpenalized fit exists."""
    rng = np.random.default_rng(3)
    X = rng.normal(size=(100, 3))
    probability = 1 / (1 + np.exp(-(X @ [1.5, -2.0, 0.5] + 0.5)))
    y = (rng.random(100) < probability).astype(int)
    return X, y


# sklearn's C is 1 / alpha (alpha = 0 is C = inf: no penalty).
@pytest.mark.parametrize(
    ("alpha", "C"),
    [(1.0, 1.0), (5.0, 0.2), (0.0, np.inf)],
    ids=["alpha-1", "alpha-5", "no-penalty"],
)
@pytest.mark.parametrize("fit_intercept", [True, False], ids=["intercept", "no-int"])
def test_fit_matches_sklearn_on_noisy_data(
    alpha: float, C: float, fit_intercept: bool
) -> None:
    X, y = _noisy_binary_data()
    ours = LogisticRegression(
        alpha=alpha,
        fit_intercept=fit_intercept,
        solver="gradient_descent",
        learning_rate=0.1,
        max_iter=200_000,
        tol=1e-12,
    ).fit(X, y)

    reference = SklearnLogisticRegression(
        C=C, fit_intercept=fit_intercept, tol=1e-12, max_iter=10_000
    ).fit(X, y)

    # Both solvers are iterative and stop on a gradient tolerance, so the
    # parameters agree only to the solvers' accuracy (observed: below 1e-7).
    # strict=True also checks that the shapes are the same.
    np.testing.assert_allclose(
        ours.coef_, reference.coef_, rtol=1e-6, atol=1e-6, strict=True
    )
    np.testing.assert_allclose(
        ours.intercept_, reference.intercept_, rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(
        ours.predict_proba(X), reference.predict_proba(X), rtol=1e-6, atol=1e-6
    )
    np.testing.assert_array_equal(ours.predict(X), reference.predict(X))


@pytest.mark.parametrize(
    ("alpha", "C"),
    [(1.0, 1.0), (5.0, 0.2), (0.0, np.inf)],
    ids=["alpha-1", "alpha-5", "no-penalty"],
)
@pytest.mark.parametrize("fit_intercept", [True, False], ids=["intercept", "no-int"])
def test_multiclass_fit_matches_sklearn(
    alpha: float, C: float, fit_intercept: bool
) -> None:
    X, y = _three_class_data()
    ours = LogisticRegression(
        alpha=alpha,
        fit_intercept=fit_intercept,
        solver="gradient_descent",
        learning_rate=0.5,
        max_iter=200_000,
        tol=1e-12,
    ).fit(X, y)

    reference = SklearnLogisticRegression(
        C=C, fit_intercept=fit_intercept, solver="newton-cg", tol=1e-12, max_iter=10_000
    ).fit(X, y)

    # Two iterative solvers, so a loose rtol (observed difference: below 1e-10).
    # newton-cg is used because sklearn's default lbfgs stops about 1e-6 short
    # here. Without a penalty the weights are only defined up to a common shift;
    # both solvers start at zero and so pick the rows that sum to zero.
    np.testing.assert_allclose(
        ours.coef_, reference.coef_, rtol=1e-8, atol=1e-8, strict=True
    )
    np.testing.assert_allclose(
        ours.intercept_, reference.intercept_, rtol=1e-8, atol=1e-8
    )
    np.testing.assert_allclose(
        ours.predict_proba(X), reference.predict_proba(X), rtol=1e-8, atol=1e-8
    )
    np.testing.assert_allclose(
        ours.decision_function(X),
        reference.decision_function(X),
        rtol=1e-8,
        atol=1e-8,
    )
    np.testing.assert_array_equal(ours.predict(X), reference.predict(X))


# L-BFGS converges fast enough for a tighter comparison than the 1e-6 of the
# binary gradient descent test. Both stop on a gradient tolerance: at tol=1e-8
# the observed difference is below 5e-8, hence 1e-7. A smaller tol is not used
# because the loss then becomes flat to machine precision on some of these fits
# and the line search gives up with a ConvergenceWarning. newton-cg is the
# reference because it reaches a much tighter tolerance.
@pytest.mark.parametrize(
    ("alpha", "C"),
    [(1.0, 1.0), (5.0, 0.2), (0.0, np.inf)],
    ids=["alpha-1", "alpha-5", "no-penalty"],
)
@pytest.mark.parametrize("fit_intercept", [True, False], ids=["intercept", "no-int"])
@pytest.mark.parametrize(
    "data", [_noisy_binary_data, _three_class_data], ids=["binary", "multiclass"]
)
def test_lbfgs_fit_matches_sklearn(
    data: Callable[[], tuple[np.ndarray, np.ndarray]],
    alpha: float,
    C: float,
    fit_intercept: bool,
) -> None:
    X, y = data()
    ours = LogisticRegression(alpha=alpha, fit_intercept=fit_intercept, tol=1e-8).fit(
        X, y
    )

    reference = SklearnLogisticRegression(
        C=C, fit_intercept=fit_intercept, solver="newton-cg", tol=1e-12, max_iter=10_000
    ).fit(X, y)

    np.testing.assert_allclose(
        ours.coef_, reference.coef_, rtol=0, atol=1e-7, strict=True
    )
    np.testing.assert_allclose(ours.intercept_, reference.intercept_, rtol=0, atol=1e-7)
    np.testing.assert_allclose(
        ours.predict_proba(X), reference.predict_proba(X), rtol=0, atol=1e-7
    )
    np.testing.assert_array_equal(ours.predict(X), reference.predict(X))


def test_two_class_softmax_with_double_alpha_matches_the_sigmoid_model() -> None:
    X, y = _noisy_binary_data()
    binary = LogisticRegression(
        alpha=1.0, solver="gradient_descent", max_iter=200_000, tol=1e-12
    ).fit(X, y)

    params, _ = gradient_descent(
        lambda theta: _softmax_gradient(
            theta, X, np.eye(2)[y], alpha=2.0, fit_intercept=True
        ),
        np.zeros(8),
        learning_rate=0.1,
        max_iter=200_000,
        tol=1e-12,
    )

    # Only the difference of the two rows matters for the probabilities. The
    # penalty splits it evenly between them, which halves its cost: hence
    # alpha = 2 here. Both runs stop on a 1e-12 gradient norm.
    rows = params.reshape(2, 4)
    np.testing.assert_allclose(rows[1, :3] - rows[0, :3], binary.coef_[0], atol=1e-8)
    np.testing.assert_allclose(rows[1, 3] - rows[0, 3], binary.intercept_[0], atol=1e-8)


@pytest.mark.parametrize("solver", ["lbfgs", "gradient_descent"])
@pytest.mark.parametrize("alpha", [0.0, 1.0], ids=["no-penalty", "penalty"])
def test_multiclass_parameters_sum_to_zero_across_classes(
    alpha: float, solver: str
) -> None:
    X, y = _three_class_data()

    model = LogisticRegression(alpha=alpha, solver=solver, max_iter=10_000).fit(X, y)

    # The gradients sum to zero over the classes (P and Y both sum to 1 in each
    # row), and both solvers only combine gradients, so starting from zero they
    # never leave that subspace.
    np.testing.assert_allclose(model.coef_.sum(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(model.intercept_.sum(), 0.0, atol=1e-12)


# --- SGD ---------------------------------------------------------------------


def test_batch_gradient_on_one_sample_uses_only_that_sample() -> None:
    X = np.array([[5.0], [2.0]])
    y = np.array([0.0, 1.0])

    gradient = _batch_gradient(
        np.array([0.0, 0.0]),
        np.array([1]),
        X,
        y,
        gradient=_gradient,
        alpha=4.0,
        fit_intercept=True,
    )

    # second sample only, at zero: p - y = 0.5 - 1 = -0.5, so d/dw = 2 * (-0.5)
    # = -1 and d/db = -0.5. The penalty is 0 at w = 0.
    np.testing.assert_allclose(gradient, [-1.0, -0.5])


@pytest.mark.parametrize(
    ("gradient", "params", "targets", "expected"),
    [
        # x = 0 leaves no data term for the weight, so only the penalty remains:
        # alpha * w / n = 4 * 1 / 2 = 2 (it would be 4 with the batch size 1).
        (_gradient, [1.0], np.array([0.0, 1.0]), [2.0]),
        # The same with one weight per class: 4 * [-1, 1] / 2.
        (_softmax_gradient, [-1.0, 1.0], np.eye(2), [-2.0, 2.0]),
    ],
    ids=["binary", "softmax"],
)
def test_batch_gradient_divides_the_penalty_by_the_number_of_samples(
    gradient: Callable[..., FloatArray],
    params: list[float],
    targets: FloatArray,
    expected: list[float],
) -> None:
    X = np.array([[5.0], [0.0]])

    result = _batch_gradient(
        np.array(params),
        np.array([1]),
        X,
        targets,
        gradient=gradient,
        alpha=4.0,
        fit_intercept=False,
    )

    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize("fit_intercept", [True, False], ids=["intercept", "no-int"])
@pytest.mark.parametrize(
    ("gradient", "targets"),
    [
        (_gradient, np.random.default_rng(7).integers(0, 2, 20).astype(float)),
        (_softmax_gradient, np.eye(3)[np.random.default_rng(7).integers(0, 3, 20)]),
    ],
    ids=["binary", "softmax"],
)
def test_batch_gradient_over_every_sample_is_exactly_the_full_gradient(
    gradient: Callable[..., FloatArray], targets: FloatArray, fit_intercept: bool
) -> None:
    rng = np.random.default_rng(4)
    X = rng.normal(size=(20, 3))
    n_rows = 1 if targets.ndim == 1 else 3
    params = rng.normal(size=n_rows * (3 + fit_intercept))

    result = _batch_gradient(
        params,
        rng.permutation(20),
        X,
        targets,
        gradient=gradient,
        alpha=3.0,
        fit_intercept=fit_intercept,
    )

    full = gradient(params, X, targets, alpha=3.0, fit_intercept=fit_intercept)
    np.testing.assert_array_equal(result, full)


@pytest.mark.parametrize("fit_intercept", [True, False], ids=["intercept", "no-int"])
@pytest.mark.parametrize(
    "data", [_noisy_binary_data, _three_class_data], ids=["binary", "multiclass"]
)
def test_sgd_with_full_batches_equals_gradient_descent_exactly(
    data: Callable[[], tuple[np.ndarray, np.ndarray]], fit_intercept: bool
) -> None:
    X, y = data()
    sgd_model = LogisticRegression(
        fit_intercept=fit_intercept,
        solver="sgd",
        max_iter=4,
        batch_size=len(y),
        random_state=0,
    )
    gd_model = LogisticRegression(
        fit_intercept=fit_intercept, solver="gradient_descent", max_iter=4
    )

    with pytest.warns(ConvergenceWarning, match="SGD did not converge"):
        sgd_model.fit(X, y)
    with pytest.warns(ConvergenceWarning, match="Gradient descent did not"):
        gd_model.fit(X, y)

    np.testing.assert_array_equal(sgd_model.coef_, gd_model.coef_)
    np.testing.assert_array_equal(sgd_model.intercept_, gd_model.intercept_)
    assert sgd_model.n_iter_ == 4


def test_sgd_with_batches_of_one_updates_the_weight_once_per_sample() -> None:
    model = LogisticRegression(
        alpha=0.0,
        fit_intercept=False,
        solver="sgd",
        learning_rate=1.0,
        batch_size=1,
        max_iter=1,
    )

    with pytest.warns(ConvergenceWarning, match="did not converge"):
        model.fit([[1.0], [-1.0]], [1, 0])

    # Both samples give the same gradient, sigmoid(w) - 1, so the shuffle
    # cannot matter. From w = 0 the first step gives 0.5; the second adds
    # 1 - sigmoid(0.5) = 0.3775406687981454.
    np.testing.assert_allclose(model.coef_, [[0.8775406687981454]])


def test_sgd_with_the_same_seed_gives_identical_parameters() -> None:
    X, y = _noisy_binary_data()

    first = LogisticRegression(solver="sgd", batch_size=8, random_state=3).fit(X, y)
    second = LogisticRegression(solver="sgd", batch_size=8, random_state=3).fit(X, y)

    np.testing.assert_array_equal(first.coef_, second.coef_)
    np.testing.assert_array_equal(first.intercept_, second.intercept_)


def test_sgd_with_different_seeds_gives_different_parameters() -> None:
    X, y = _noisy_binary_data()

    first = LogisticRegression(solver="sgd", batch_size=8, random_state=3).fit(X, y)
    second = LogisticRegression(solver="sgd", batch_size=8, random_state=4).fit(X, y)

    assert not np.array_equal(first.coef_, second.coef_)


def test_sgd_with_a_generator_matches_the_seed_that_built_it() -> None:
    X, y = _noisy_binary_data()

    seeded = LogisticRegression(solver="sgd", batch_size=8, random_state=3).fit(X, y)
    generator = LogisticRegression(
        solver="sgd", batch_size=8, random_state=np.random.default_rng(3)
    ).fit(X, y)

    np.testing.assert_array_equal(generator.coef_, seeded.coef_)


@pytest.mark.parametrize("fit_intercept", [True, False], ids=["intercept", "no-int"])
@pytest.mark.parametrize(
    "data", [_noisy_binary_data, _three_class_data], ids=["binary", "multiclass"]
)
def test_sgd_stays_close_to_the_lbfgs_solution(
    data: Callable[[], tuple[np.ndarray, np.ndarray]], fit_intercept: bool
) -> None:
    X, y = data()

    ours = LogisticRegression(
        fit_intercept=fit_intercept,
        solver="sgd",
        learning_rate=0.05,
        batch_size=10,
        random_state=0,
    ).fit(X, y)
    reference = LogisticRegression(fit_intercept=fit_intercept, tol=1e-8).fit(X, y)

    # A constant step on overlapping classes keeps the parameters moving around
    # the minimum, by an amount that grows with the learning rate, hence the
    # small one. The observed differences are below 0.02 for the parameters and
    # 0.006 for the probabilities.
    np.testing.assert_allclose(ours.coef_, reference.coef_, rtol=0, atol=0.05)
    np.testing.assert_allclose(ours.intercept_, reference.intercept_, rtol=0, atol=0.05)
    np.testing.assert_allclose(
        ours.predict_proba(X), reference.predict_proba(X), rtol=0, atol=0.02
    )


def test_sgd_stops_after_n_iter_no_change_epochs_without_improvement() -> None:
    model = LogisticRegression(solver="sgd", n_iter_no_change=3)

    model.fit([[1.0], [1.0]], [0, 1])

    # The gradient is 0 at the start, so the loss never changes. The first epoch
    # has nothing to beat and counts as an improvement; the next three do not.
    assert model.n_iter_ == 4
    np.testing.assert_allclose(model.coef_, [[0.0]], atol=1e-12)


def test_sgd_with_a_large_tol_counts_small_gains_as_no_improvement() -> None:
    model = LogisticRegression(solver="sgd", tol=100.0, n_iter_no_change=2)

    model.fit([[1.0], [-1.0]], [1, 0])

    # The loss starts below 100, so no later epoch can beat it by that much.
    assert model.n_iter_ == 3


def test_sgd_without_enough_epochs_warns() -> None:
    model = LogisticRegression(solver="sgd", max_iter=3)

    message = (
        "SGD did not converge within max_iter=3 epochs. Increase max_iter, or "
        "lower learning_rate or tol, or scale the features."
    )
    with pytest.warns(ConvergenceWarning, match=re.escape(message)):
        model.fit([[1.0], [-1.0]], [1, 0])

    assert model.n_iter_ == 3


def test_sgd_stopping_with_a_higher_loss_warns() -> None:
    model = LogisticRegression(
        alpha=0.0,
        fit_intercept=False,
        solver="sgd",
        learning_rate=30.0,
        n_iter_no_change=2,
    )

    # The best weight is ln 2, with a loss of 0.64, but a step of 30 jumps to
    # w = 5 (loss 1.7), then back past the minimum, never getting closer.
    with pytest.warns(ConvergenceWarning, match="higher loss than it started with"):
        model.fit([[1.0], [1.0], [1.0]], [1, 1, 0])

    assert model.n_iter_ == 3


def test_sgd_with_a_huge_learning_rate_raises_value_error() -> None:
    model = LogisticRegression(solver="sgd", alpha=1.0, learning_rate=1e200)

    with pytest.raises(ValueError, match="SGD diverged"):
        model.fit([[-1.0], [0.0], [1.0]], [0, 1, 2])


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"learning_rate": 0.0}, "learning_rate must be finite and > 0, got 0.0."),
        ({"batch_size": 0}, "batch_size must be >= 1, got 0."),
        ({"max_iter": 0}, "max_iter must be >= 1, got 0."),
        ({"tol": -1.0}, "tol must be finite and >= 0, got -1.0."),
        ({"n_iter_no_change": 0}, "n_iter_no_change must be >= 1, got 0."),
        (
            {"random_state": "seed"},
            "random_state must be None, an int or a numpy.random.Generator, got str.",
        ),
    ],
    ids=["lr", "batch-size", "max-iter", "tol", "no-change", "random-state"],
)
def test_sgd_with_invalid_hyperparameter_raises_value_error(
    params: dict[str, object], message: str
) -> None:
    model = LogisticRegression(solver="sgd", **params)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match=re.escape(message)):
        model.fit([[1.0], [2.0]], [0, 1])


def test_other_solvers_ignore_the_sgd_hyperparameters() -> None:
    model = LogisticRegression(batch_size=0, n_iter_no_change=0, random_state="x")  # type: ignore[arg-type]

    model.fit([[1.0], [-1.0]], [1, 0])

    assert model.coef_[0, 0] > 0


# --- Properties -------------------------------------------------------------

# A fixed, well-conditioned X: Hypothesis varies the labels and the
# hyperparameters, not the design matrix, so failures reflect the properties
# and not ill-conditioning.
_X_FIXED = np.random.default_rng(1).normal(size=(30, 3))
# The first two labels are fixed so that both classes are always present.
_labels = hnp.arrays(np.int64, 28, elements=st.integers(0, 1)).map(
    lambda rest: np.concatenate([[0, 1], rest])
)
_alphas = st.floats(min_value=1.0, max_value=50.0)

# Fitting is iterative, so these properties run fewer examples. Each solver
# comes with a stopping tolerance it can reach without a ConvergenceWarning
# (pytest turns one into an error) and the accuracy that tolerance allows when
# comparing two fits: the curvature is at least alpha / n >= 1/30, so a gradient
# norm below tol leaves an error of at most about 30 * tol.
_FEW_EXAMPLES = settings(max_examples=25)
_SOLVERS = pytest.mark.parametrize(
    ("fit_kwargs", "atol"),
    [
        ({"solver": "lbfgs", "tol": 1e-7}, 1e-5),
        ({"solver": "gradient_descent", "tol": 1e-10, "max_iter": 20_000}, 1e-8),
    ],
    ids=["lbfgs", "gd"],
)


@_SOLVERS
@_FEW_EXAMPLES
@given(y=_labels, alpha=_alphas)
def test_predict_proba_gives_valid_probabilities_consistent_with_predict(
    y: FloatArray, alpha: float, fit_kwargs: dict[str, object], atol: float
) -> None:
    model = LogisticRegression(alpha=alpha, **fit_kwargs).fit(_X_FIXED, y)  # type: ignore[arg-type]

    proba = model.predict_proba(_X_FIXED)

    assert np.all((proba >= 0.0) & (proba <= 1.0))
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=0, atol=1e-12)
    # argmax picks the first column on a tie, matching the documented rule.
    np.testing.assert_array_equal(
        model.predict(_X_FIXED), model.classes_[proba.argmax(axis=1)]
    )


@_SOLVERS
@_FEW_EXAMPLES
@given(y=_labels, alpha=_alphas)
def test_fit_with_swapped_labels_negates_the_parameters(
    y: FloatArray, alpha: float, fit_kwargs: dict[str, object], atol: float
) -> None:
    model = LogisticRegression(alpha=alpha, **fit_kwargs)  # type: ignore[arg-type]

    original = model.fit(_X_FIXED, y).coef_.copy(), model.intercept_.copy()
    swapped = model.fit(_X_FIXED, 1 - y).coef_.copy(), model.intercept_.copy()

    # sigmoid(-z) = 1 - sigmoid(z): swapping the classes mirrors the whole
    # optimization, so (w, b) -> (-w, -b).
    np.testing.assert_allclose(swapped[0], -original[0], atol=atol)
    np.testing.assert_allclose(swapped[1], -original[1], atol=atol)


@_SOLVERS
@_FEW_EXAMPLES
@given(y=_labels, alpha=_alphas, order=st.permutations(range(30)))
def test_fit_is_invariant_to_the_order_of_the_training_samples(
    y: FloatArray,
    alpha: float,
    order: list[int],
    fit_kwargs: dict[str, object],
    atol: float,
) -> None:
    model = LogisticRegression(alpha=alpha, **fit_kwargs)  # type: ignore[arg-type]

    original = model.fit(_X_FIXED, y).coef_.copy()
    shuffled = model.fit(_X_FIXED[order], y[order]).coef_.copy()

    # The loss is a sum over samples, so row order cannot matter; the sums
    # are only reordered, which changes round-off.
    np.testing.assert_allclose(shuffled, original, atol=atol)


@_SOLVERS
@_FEW_EXAMPLES
@given(y=_labels, alpha=_alphas, extra=st.floats(min_value=0.0, max_value=50.0))
def test_fit_with_larger_alpha_never_increases_coef_norm(
    y: FloatArray,
    alpha: float,
    extra: float,
    fit_kwargs: dict[str, object],
    atol: float,
) -> None:
    smaller = LogisticRegression(alpha=alpha, **fit_kwargs).fit(_X_FIXED, y)  # type: ignore[arg-type]
    larger = LogisticRegression(alpha=alpha + extra, **fit_kwargs).fit(_X_FIXED, y)  # type: ignore[arg-type]

    # The penalized minimum shrinks monotonically in alpha. The slack covers
    # the stopping tolerance.
    assert np.linalg.norm(larger.coef_) <= np.linalg.norm(smaller.coef_) + atol


# The same design matrix with three classes, all of them always present.
_labels_three = hnp.arrays(np.int64, 27, elements=st.integers(0, 2)).map(
    lambda rest: np.concatenate([[0, 1, 2], rest])
)


@_SOLVERS
@_FEW_EXAMPLES
@given(y=_labels_three, alpha=_alphas)
def test_multiclass_predict_proba_is_valid_and_consistent_with_predict(
    y: FloatArray, alpha: float, fit_kwargs: dict[str, object], atol: float
) -> None:
    model = LogisticRegression(alpha=alpha, **fit_kwargs).fit(_X_FIXED, y)  # type: ignore[arg-type]

    proba = model.predict_proba(_X_FIXED)

    assert np.all((proba >= 0.0) & (proba <= 1.0))
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(
        model.predict(_X_FIXED), model.classes_[proba.argmax(axis=1)]
    )


@_SOLVERS
@_FEW_EXAMPLES
@given(y=_labels_three, alpha=_alphas, new_label=st.permutations(range(3)))
def test_multiclass_fit_with_permuted_labels_permutes_the_probability_columns(
    y: FloatArray,
    alpha: float,
    new_label: list[int],
    fit_kwargs: dict[str, object],
    atol: float,
) -> None:
    model = LogisticRegression(alpha=alpha, **fit_kwargs)  # type: ignore[arg-type]

    original = model.fit(_X_FIXED, y).predict_proba(_X_FIXED)
    permuted = model.fit(_X_FIXED, np.array(new_label)[y.astype(int)]).predict_proba(
        _X_FIXED
    )

    # Class k is now called new_label[k], so its column moves there. No class is
    # special in the softmax loss, so only the solver's accuracy separates them.
    np.testing.assert_allclose(permuted[:, new_label], original, atol=atol)


_shifts = st.floats(min_value=-100.0, max_value=100.0)


@given(
    weight_shift=hnp.arrays(np.float64, 3, elements=_shifts),
    intercept_shift=_shifts,
)
def test_multiclass_adding_the_same_parameters_to_every_class_changes_nothing(
    weight_shift: FloatArray, intercept_shift: float
) -> None:
    rng = np.random.default_rng(5)
    model = LogisticRegression()
    model.coef_ = rng.normal(size=(3, 3))
    model.intercept_ = rng.normal(size=3)
    model.classes_ = np.array([0, 1, 2])
    model.n_features_in_ = 3
    original = model.predict_proba(_X_FIXED)

    # Every logit of a sample x moves by the same x @ weight_shift + constant.
    model.coef_ = model.coef_ + weight_shift
    model.intercept_ = model.intercept_ + intercept_shift
    shifted = model.predict_proba(_X_FIXED)

    # Logits reach about 1000, where rounding costs about 1e-13.
    np.testing.assert_allclose(shifted, original, rtol=0, atol=1e-11)


# --- Errors and edge cases --------------------------------------------------


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"alpha": -1.0}, "alpha must be finite and >= 0"),
        ({"alpha": float("nan")}, "alpha must be finite and >= 0"),
        ({"alpha": float("inf")}, "alpha must be finite and >= 0"),
        (
            {"solver": "gradient_descent", "learning_rate": 0.0},
            "learning_rate must be finite and > 0",
        ),
        ({"solver": "lbfgs", "max_iter": 0}, "max_iter must be >= 1"),
        ({"solver": "lbfgs", "tol": -1.0}, "tol must be finite and >= 0"),
        ({"solver": "gradient_descent", "max_iter": 0}, "max_iter must be >= 1"),
        ({"solver": "gradient_descent", "tol": -1.0}, "tol must be finite and >= 0"),
    ],
    ids=[
        "alpha-negative",
        "alpha-nan",
        "alpha-inf",
        "gd-lr",
        "lbfgs-max-iter",
        "lbfgs-tol",
        "gd-max-iter",
        "gd-tol",
    ],
)
def test_fit_with_invalid_hyperparameter_raises_value_error(
    params: dict[str, object], message: str
) -> None:
    model = LogisticRegression(**params)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match=message):
        model.fit([[1.0], [2.0]], [0, 1])


def test_fit_with_unknown_solver_raises_value_error_naming_the_solvers() -> None:
    model = LogisticRegression(solver="newton")
    message = r"^solver must be 'lbfgs', 'gradient_descent' or 'sgd', got 'newton'\.$"

    with pytest.raises(ValueError, match=message):
        model.fit([[1.0], [2.0]], [0, 1])


def test_fit_with_lbfgs_ignores_an_invalid_learning_rate() -> None:
    model = LogisticRegression(solver="lbfgs", learning_rate=-1.0)

    model.fit([[1.0], [-1.0]], [1, 0])

    assert model.coef_[0, 0] > 0


def test_init_defaults_are_documented_values() -> None:
    assert LogisticRegression().get_params() == {
        "alpha": 1.0,
        "fit_intercept": True,
        "solver": "lbfgs",
        "learning_rate": 0.1,
        "max_iter": 1000,
        "tol": 1e-6,
        "batch_size": 32,
        "n_iter_no_change": 5,
        "random_state": None,
    }


def test_init_stores_hyperparameters_unchanged() -> None:
    model = LogisticRegression(
        alpha=0.5,
        fit_intercept=False,
        solver="gradient_descent",
        learning_rate=0.2,
        max_iter=7,
        tol=1e-3,
        batch_size=4,
        n_iter_no_change=2,
        random_state=9,
    )

    assert model.get_params() == {
        "alpha": 0.5,
        "fit_intercept": False,
        "solver": "gradient_descent",
        "learning_rate": 0.2,
        "max_iter": 7,
        "tol": 1e-3,
        "batch_size": 4,
        "n_iter_no_change": 2,
        "random_state": 9,
    }


def test_fit_with_a_single_sample_raises_value_error() -> None:
    with pytest.raises(ValueError, match="got 1"):
        LogisticRegression().fit([[1.0]], [0])


def test_fit_with_a_single_feature_works() -> None:
    model = LogisticRegression().fit([[-2.0], [-1.0], [1.0], [2.0]], [0, 0, 1, 1])

    assert model.coef_.shape == (1, 1)
    assert model.coef_[0, 0] > 0  # larger x makes the positive class more likely


def test_fit_on_separable_data_without_penalty_warns_and_grows_the_weight() -> None:
    model = LogisticRegression(alpha=0.0, solver="gradient_descent", max_iter=100)

    with pytest.warns(ConvergenceWarning, match="did not converge"):
        model.fit([[1.0], [-1.0]], [1, 0])

    # No finite weight minimizes the loss: it keeps increasing, so the run
    # ends at max_iter. Each step adds lr * (1 - sigmoid(w)) / 2 > 0.
    assert model.n_iter_ == 100
    assert model.coef_[0, 0] > 1.0


def test_fit_on_separable_data_with_penalty_converges() -> None:
    model = LogisticRegression(alpha=1.0, solver="gradient_descent")

    model.fit([[1.0], [-1.0]], [1, 0])

    # The penalty gives the loss a finite minimizer, so no warning is raised
    # (pytest would turn one into an error) and the weight stays moderate.
    assert 0.0 < model.coef_[0, 0] < 5.0
    assert model.n_iter_ < 1000


# mutmut wraps every function in a trampoline, which adds a stack frame and so
# shifts where stacklevel points. The test is only meaningful without it.
@pytest.mark.skipif(
    "mutmut" in sys.modules, reason="mutmut's trampoline changes the call stack"
)
@pytest.mark.parametrize("solver", ["lbfgs", "gradient_descent", "sgd"])
def test_convergence_warning_points_at_the_callers_fit_line(solver: str) -> None:
    model = LogisticRegression(solver=solver, max_iter=1)

    with pytest.warns(ConvergenceWarning) as record:
        model.fit([[1.0], [-1.0]], [1, 0])

    # stacklevel=3 blames the line that called fit (this file), not the
    # library's internals.
    assert record[0].filename == __file__


def test_refit_replaces_everything_learned_from_the_previous_data() -> None:
    model = LogisticRegression()
    model.fit([[1.0, 0.0], [-1.0, 0.5], [0.5, -1.0]], [1, 0, 1])

    model.fit([[-2.0], [-1.0], [1.0], [2.0]], ["no", "no", "yes", "yes"])

    assert model.n_features_in_ == 1
    assert model.coef_.shape == (1, 1)
    np.testing.assert_array_equal(model.classes_, ["no", "yes"])


@pytest.mark.parametrize(
    ("first_y", "second_y", "n_rows"),
    [([0, 1, 2, 0], [0, 1, 1, 0], 1), ([0, 1, 1, 0], [0, 1, 2, 0], 3)],
    ids=["multiclass-then-binary", "binary-then-multiclass"],
)
def test_refit_with_a_different_number_of_classes_updates_every_shape(
    first_y: list[int], second_y: list[int], n_rows: int
) -> None:
    X = [[1.0, 0.0], [-1.0, 0.5], [0.5, -1.0], [0.0, 1.0]]
    model = LogisticRegression().fit(X, first_y)

    model.fit(X, second_y)

    assert model.coef_.shape == (n_rows, 2)
    assert model.intercept_.shape == (n_rows,)
    assert model.predict_proba(X).shape == (4, len(set(second_y)))


def test_multiclass_fit_with_string_labels_predicts_the_original_labels() -> None:
    # Three tight groups on a triangle, far enough apart to be separated.
    X = [[0.0, 3.0], [0.1, 3.1], [-3.0, -2.0], [-3.1, -2.1], [3.0, -2.0], [3.1, -2.1]]
    y = ["top", "top", "left", "left", "right", "right"]

    model = LogisticRegression().fit(X, y)

    np.testing.assert_array_equal(model.classes_, ["left", "right", "top"])
    np.testing.assert_array_equal(model.predict(X), y)
    assert model.score(X, y) == 1.0


def test_multiclass_fit_with_a_single_feature_works() -> None:
    model = LogisticRegression()

    model.fit([[-3.0], [0.0], [3.0]], [0, 1, 2])

    assert model.coef_.shape == (3, 1)
    np.testing.assert_array_equal(model.predict([[-3.0], [0.0], [3.0]]), [0, 1, 2])


def test_multiclass_fit_with_too_large_learning_rate_raises_value_error() -> None:
    # The penalty step multiplies w by 1 - lr * alpha / n, which blows up.
    model = LogisticRegression(alpha=1.0, solver="gradient_descent", learning_rate=1e10)

    with pytest.raises(ValueError, match="diverged"):
        model.fit([[-1.0], [0.0], [1.0]], [0, 1, 2])
