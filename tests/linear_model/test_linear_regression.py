"""Tests for mlfs.linear_model.LinearRegression."""

import re
import sys

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from scipy.optimize import approx_fprime
from sklearn.linear_model import LinearRegression as SklearnLinearRegression

from mlfs._typing import FloatArray
from mlfs.exceptions import ConvergenceWarning, NotFittedError
from mlfs.linear_model import LinearRegression
from mlfs.linear_model._linear_regression import (
    _batch_gradient,
    _gradient,
    _loss_and_gradient,
)
from mlfs.utils.estimator_checks import check_estimator

# --- Contract ---------------------------------------------------------------


@pytest.mark.parametrize(
    "estimator",
    [
        LinearRegression(),
        LinearRegression(fit_intercept=False),
        LinearRegression(
            solver="gradient_descent", learning_rate=0.1, max_iter=5000, tol=1e-8
        ),
        LinearRegression(solver="lbfgs"),
        LinearRegression(solver="lbfgs", fit_intercept=False),
        LinearRegression(solver="sgd", learning_rate=0.1, batch_size=8),
        LinearRegression(
            solver="sgd", learning_rate=0.1, batch_size=8, fit_intercept=False
        ),
    ],
    ids=[
        "defaults",
        "no-intercept",
        "gradient-descent",
        "lbfgs",
        "lbfgs-no-int",
        "sgd",
        "sgd-no-int",
    ],
)
def test_linear_regression_satisfies_estimator_contract(
    estimator: LinearRegression,
) -> None:
    check_estimator(estimator)


# --- Known answers ----------------------------------------------------------


def test_fit_with_exact_line_recovers_slope_and_intercept() -> None:
    X = [[0], [1], [2], [3], [4]]
    y = [1, 3, 5, 7, 9]  # y = 2x + 1

    model = LinearRegression().fit(X, y)

    # means: x̄ = 2, ȳ = 5; centered slope 2; intercept = 5 - 2 * 2 = 1
    np.testing.assert_allclose(model.coef_, [2.0])
    assert model.intercept_ == pytest.approx(1.0)


def test_fit_with_identical_rows_returns_zero_weight_and_mean_of_y() -> None:
    X = [[1], [1], [1]]
    y = [1, 2, 6]

    model = LinearRegression().fit(X, y)

    # centered X = 0, so w = 0; b = mean(y) = (1+2+6)/3 = 3
    np.testing.assert_allclose(model.coef_, [0.0], atol=1e-12)
    assert model.intercept_ == pytest.approx(3.0)


def test_fit_with_fit_intercept_false_returns_slope_and_zero_intercept() -> None:
    X = [[0], [1], [2], [3], [4]]
    y = [1, 3, 5, 7, 9]  # y = 2x + 1

    model = LinearRegression(fit_intercept=False).fit(X, y)

    # w = Σxy / Σx² = (0+3+10+21+36) / (0+1+4+9+16) = 70/30 = 7/3
    np.testing.assert_allclose(model.coef_, [7.0 / 3.0])
    assert model.intercept_ == pytest.approx(0.0)


def test_fit_with_exact_plane_recovers_both_weights_and_intercept() -> None:
    X = [[0, 0], [1, 0], [0, 1], [1, 1]]
    y = [1, 3, -2, 0]  # y = 1 + 2*x1 - 3*x2

    model = LinearRegression().fit(X, y)

    np.testing.assert_allclose(model.coef_, [2.0, -3.0], atol=1e-12)
    assert model.intercept_ == pytest.approx(1.0)


def test_fit_with_collinear_features_returns_minimum_norm_weights() -> None:
    X = [[1, 2], [2, 4], [3, 6]]  # second column is twice the first
    y = [1, 2, 3]

    model = LinearRegression(fit_intercept=False).fit(X, y)

    # Every w with w1 + 2*w2 = 1 fits exactly; the one with the smallest norm
    # is the projection of the origin onto that line: (1, 2) / (1 + 4).
    np.testing.assert_allclose(model.coef_, [0.2, 0.4], atol=1e-12)


def test_fit_with_single_sample_and_intercept_returns_zero_weight() -> None:
    model = LinearRegression().fit([[5]], [3])

    # Centering makes X all zeros, so the weight is 0 and b = mean(y) = 3.
    np.testing.assert_allclose(model.coef_, [0.0], atol=1e-12)
    assert model.intercept_ == pytest.approx(3.0)


def test_predict_after_fitting_exact_line_returns_line_values() -> None:
    model = LinearRegression().fit([[0], [1], [2], [3], [4]], [1, 3, 5, 7, 9])

    y_pred = model.predict([[3], [10]])

    np.testing.assert_allclose(y_pred, [7.0, 21.0])  # 2x + 1


# --- Reference: scikit-learn ------------------------------------------------


@pytest.mark.parametrize(
    "fit_intercept", [True, False], ids=["intercept", "no-intercept"]
)
def test_fit_matches_sklearn_on_noisy_data(fit_intercept: bool) -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 3))
    y = X @ [1.5, -2.0, 0.5] + 3.0 + rng.normal(scale=0.5, size=50)

    ours = LinearRegression(fit_intercept=fit_intercept).fit(X, y)
    reference = SklearnLinearRegression(fit_intercept=fit_intercept).fit(X, y)

    np.testing.assert_allclose(ours.coef_, reference.coef_, rtol=1e-7)
    np.testing.assert_allclose(ours.intercept_, reference.intercept_, rtol=1e-7)
    np.testing.assert_allclose(ours.predict(X), reference.predict(X), rtol=1e-7)


# --- Properties -------------------------------------------------------------

# A fixed, well-conditioned X: Hypothesis varies the targets, not the design
# matrix, so failures reflect the properties and not ill-conditioning.
_X_FIXED = np.random.default_rng(1).normal(size=(20, 3))
_bounded = st.floats(min_value=-10, max_value=10, allow_nan=False)
_targets = hnp.arrays(np.float64, 20, elements=_bounded)
_weights = hnp.arrays(np.float64, 3, elements=_bounded)

# Round-off is about 1e-15 times the data magnitude (<= ~100) times the
# conditioning of X, hence an absolute tolerance of 1e-8.
_ATOL = 1e-8


@given(y=_targets, c=_bounded)
def test_fit_scaling_targets_scales_coef_and_intercept(y: FloatArray, c: float) -> None:
    base = LinearRegression().fit(_X_FIXED, y)

    scaled = LinearRegression().fit(_X_FIXED, c * y)

    np.testing.assert_allclose(scaled.coef_, c * base.coef_, atol=_ATOL)
    assert scaled.intercept_ == pytest.approx(c * base.intercept_, abs=_ATOL)


@given(y=_targets, d=_bounded)
def test_fit_shifting_targets_shifts_only_the_intercept(
    y: FloatArray, d: float
) -> None:
    base = LinearRegression().fit(_X_FIXED, y)

    shifted = LinearRegression().fit(_X_FIXED, y + d)

    np.testing.assert_allclose(shifted.coef_, base.coef_, atol=_ATOL)
    assert shifted.intercept_ == pytest.approx(base.intercept_ + d, abs=_ATOL)


def test_fit_with_a_large_target_offset_keeps_the_weights_precise() -> None:
    # y lies exactly on a plane 1e9 above the origin. Centering y removes the
    # offset before solving; without it, the solver works with values near
    # 1e9 whose rounding error (about 1e9 * 2.2e-16 = 2e-7 each) leaks into
    # the weights, about 100 times more than with centering (about 3e-9).
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 3))
    w = np.array([1.0, -2.0, 0.5])

    model = LinearRegression().fit(X, X @ w + 1e9)

    np.testing.assert_allclose(model.coef_, w, rtol=0, atol=3e-8)


@given(w=_weights, b=_bounded)
def test_fit_on_exact_linear_data_recovers_generating_parameters(
    w: FloatArray, b: float
) -> None:
    y = _X_FIXED @ w + b

    model = LinearRegression().fit(_X_FIXED, y)

    np.testing.assert_allclose(model.coef_, w, atol=_ATOL)
    assert model.intercept_ == pytest.approx(b, abs=_ATOL)


# --- Gradient descent -------------------------------------------------------


def test_gradient_descent_with_one_iteration_warns_and_returns_partial_solution() -> (
    None
):
    X = [[1], [2]]
    y = [1, 2]

    with pytest.warns(ConvergenceWarning, match="did not converge"):
        model = LinearRegression(
            solver="gradient_descent",
            learning_rate=0.1,
            max_iter=1,
            fit_intercept=False,
        ).fit(X, y)

    # gradient at w = 0: X^T (X*0 - y) / n = -(1*1 + 2*2) / 2 = -2.5
    # one update: w = 0 - 0.1 * (-2.5) = 0.25
    np.testing.assert_allclose(model.coef_, [0.25])
    assert model.n_iter_ == 1


def test_gradient_descent_with_two_iterations_returns_approximate_solution() -> None:
    X = [[1], [2]]
    y = [1, 2]

    with pytest.warns(ConvergenceWarning, match="did not converge"):
        model = LinearRegression(
            solver="gradient_descent",
            learning_rate=0.1,
            max_iter=2,
            fit_intercept=False,
        ).fit(X, y)

    # after the first update w = 0.25 (see the one-iteration test)
    # gradient at w = 0.25: residuals = [0.25 - 1, 0.5 - 2] = [-0.75, -1.5]
    #   -> (1*(-0.75) + 2*(-1.5)) / 2 = -1.875
    # second update: w = 0.25 - 0.1 * (-1.875) = 0.4375
    np.testing.assert_allclose(model.coef_, [0.4375])
    assert model.n_iter_ == 2


def test_gradient_descent_with_zero_gradient_returns_zero_weight_and_no_warning() -> (
    None
):
    X = [[1], [2]]
    y = [0, 0]

    # No pytest.warns here: pyproject.toml sets filterwarnings = ["error"], so
    # a ConvergenceWarning would turn into an exception and fail this test.
    model = LinearRegression(
        solver="gradient_descent", learning_rate=0.1, fit_intercept=False
    ).fit(X, y)

    # gradient at w = 0: -(1*0 + 2*0) / 2 = 0, which is below tol, so it stops
    # before the first update (atol because the expected weight is 0)
    np.testing.assert_allclose(model.coef_, [0.0], atol=1e-12)
    assert model.n_iter_ == 0


def test_gradient_descent_with_gradient_norm_equal_to_tol_keeps_going() -> None:
    X = [[1], [2]]
    y = [1, 2]

    model = LinearRegression(
        solver="gradient_descent",
        learning_rate=0.1,
        max_iter=1,
        tol=2.5,
        fit_intercept=False,
    ).fit(X, y)

    # gradient at w = 0: -(1*1 + 2*2)/2 = -2.5, norm 2.5 == tol, so a strict "<"
    # does not stop; one update gives w = 0.25 and the new gradient is -1.875 < 2.5.
    np.testing.assert_allclose(model.coef_, [0.25])
    assert model.n_iter_ == 1


def test_gradient_descent_on_exact_line_converges_to_slope_and_intercept() -> None:
    X = [[0], [1], [2], [3], [4]]
    y = [1, 3, 5, 7, 9]  # y = 2x + 1

    model = LinearRegression(
        solver="gradient_descent", learning_rate=0.1, max_iter=10_000, tol=1e-10
    ).fit(X, y)

    # Stopping at ||gradient|| < 1e-10 leaves a weight error of about
    # tol / lambda_min (lambda_min = 2 here), far below the 1e-6 tolerance.
    np.testing.assert_allclose(model.coef_, [2.0], atol=1e-6)
    assert model.intercept_ == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize(
    "fit_intercept", [True, False], ids=["intercept", "no-intercept"]
)
def test_gradient_descent_matches_lstsq_on_noisy_data(fit_intercept: bool) -> None:
    rng = np.random.default_rng(2)
    X = rng.normal(size=(50, 3))
    y = X @ [1.5, -2.0, 0.5] + 3.0 + rng.normal(scale=0.5, size=50)
    gd = LinearRegression(
        fit_intercept=fit_intercept,
        solver="gradient_descent",
        learning_rate=0.1,
        max_iter=50_000,
        tol=1e-12,
    )

    gd.fit(X, y)
    exact = LinearRegression(fit_intercept=fit_intercept).fit(X, y)

    # Iterative solver: it stops when the gradient is below 1e-12, so the
    # weights agree with the closed form to roughly 1e-12 / lambda_min.
    np.testing.assert_allclose(gd.coef_, exact.coef_, atol=1e-8)
    assert gd.intercept_ == pytest.approx(exact.intercept_, abs=1e-8)


@given(y=_targets)
def test_gradient_descent_matches_lstsq_for_any_targets(y: FloatArray) -> None:
    gd = LinearRegression(
        solver="gradient_descent", learning_rate=0.1, max_iter=50_000, tol=1e-12
    ).fit(_X_FIXED, y)

    exact = LinearRegression().fit(_X_FIXED, y)

    # Same reasoning as above: the stopping rule bounds the weight error.
    np.testing.assert_allclose(gd.coef_, exact.coef_, atol=1e-7)
    assert gd.intercept_ == pytest.approx(exact.intercept_, abs=1e-7)


def test_gradient_descent_with_too_large_learning_rate_raises_value_error() -> None:
    model = LinearRegression(solver="gradient_descent", learning_rate=10.0)

    message = (
        "Gradient descent diverged: the weights are not finite. "
        "Use a smaller learning_rate or scale the features."
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        model.fit([[0], [1], [2], [3], [4]], [1, 3, 5, 7, 9])


def test_gradient_descent_without_enough_iterations_warns() -> None:
    model = LinearRegression(solver="gradient_descent", max_iter=3)

    message = (
        "Gradient descent did not converge within max_iter=3 iterations. "
        "Increase max_iter or learning_rate, or scale the features."
    )
    with pytest.warns(ConvergenceWarning, match=re.escape(message)):
        model.fit([[0], [1], [2], [3], [4]], [1, 3, 5, 7, 9])


# mutmut wraps every function in a trampoline, which adds a stack frame and so
# shifts where stacklevel points. The test is only meaningful without it.
@pytest.mark.skipif(
    "mutmut" in sys.modules, reason="mutmut's trampoline changes the call stack"
)
def test_gradient_descent_warning_points_at_the_callers_fit_line() -> None:
    model = LinearRegression(solver="gradient_descent", max_iter=3)

    with pytest.warns(ConvergenceWarning) as record:
        model.fit([[0], [1], [2], [3], [4]], [1, 3, 5, 7, 9])

    # stacklevel=3 blames the line that called fit (this file), not the
    # library's internals.
    assert record[0].filename == __file__


def test_refit_with_lstsq_after_gradient_descent_clears_n_iter() -> None:
    X = [[1], [2]]
    y = [0, 0]  # zero gradient at w = 0, so gradient descent stops with n_iter_ = 0
    model = LinearRegression(solver="gradient_descent").fit(X, y)
    assert model.n_iter_ == 0

    model.set_params(solver="lstsq").fit(X, y)

    assert not hasattr(model, "n_iter_")


def test_fit_with_lstsq_solver_does_not_set_n_iter() -> None:
    model = LinearRegression(solver="lstsq").fit([[0], [1]], [0, 1])

    assert not hasattr(model, "n_iter_")


# --- L-BFGS -----------------------------------------------------------------


def test_loss_and_gradient_on_two_samples_returns_hand_computed_values() -> None:
    X = np.array([[1.0], [2.0]])
    y = np.array([1.0, 2.0])

    loss, gradient = _loss_and_gradient(np.array([0.25]), X, y)

    # residuals = [0.25 - 1, 0.5 - 2] = [-0.75, -1.5]
    # loss = (0.5625 + 2.25) / (2 * 2) = 0.703125
    # gradient = (1*(-0.75) + 2*(-1.5)) / 2 = -1.875
    assert loss == pytest.approx(0.703125)
    np.testing.assert_allclose(gradient, [-1.875])


def test_gradient_matches_finite_differences_of_the_loss() -> None:
    rng = np.random.default_rng(4)
    X = rng.normal(size=(20, 3))
    y = rng.normal(size=20)
    w = rng.normal(size=3)

    gradient = _gradient(w, X, y)
    numeric = approx_fprime(w, lambda v: _loss_and_gradient(v, X, y)[0])

    # Forward differences with a step of about 1.5e-8 are only accurate to
    # roughly 1e-7.
    np.testing.assert_allclose(gradient, numeric, atol=1e-6)


@pytest.mark.parametrize(
    ("fit_intercept", "coef", "intercept"),
    # With the intercept: y = 2x + 1. Without it: w = Σxy / Σx² = 70/30.
    [(True, 2.0, 1.0), (False, 7.0 / 3.0, 0.0)],
    ids=["intercept", "no-intercept"],
)
def test_lbfgs_on_exact_line_recovers_the_least_squares_line(
    fit_intercept: bool, coef: float, intercept: float
) -> None:
    X = [[0], [1], [2], [3], [4]]
    y = [1, 3, 5, 7, 9]  # y = 2x + 1

    model = LinearRegression(
        solver="lbfgs", fit_intercept=fit_intercept, tol=1e-10
    ).fit(X, y)

    # A gradient below 1e-10 bounds the weight error by 1e-10 / lambda_min,
    # and lambda_min is 2 (centered) or 6 (not centered).
    np.testing.assert_allclose(model.coef_, [coef], atol=1e-10)
    assert model.intercept_ == pytest.approx(intercept, abs=1e-10)


@pytest.mark.parametrize(
    "reference_class",
    [LinearRegression, SklearnLinearRegression],
    ids=["lstsq", "sklearn"],
)
@pytest.mark.parametrize(
    "fit_intercept", [True, False], ids=["intercept", "no-intercept"]
)
def test_lbfgs_matches_closed_form_on_noisy_data(
    fit_intercept: bool,
    reference_class: type[LinearRegression] | type[SklearnLinearRegression],
) -> None:
    rng = np.random.default_rng(2)
    X = rng.normal(size=(50, 3))
    y = X @ [1.5, -2.0, 0.5] + 3.0 + rng.normal(scale=0.5, size=50)

    ours = LinearRegression(fit_intercept=fit_intercept, solver="lbfgs", tol=1e-10).fit(
        X, y
    )
    reference = reference_class(fit_intercept=fit_intercept).fit(X, y)

    # The loss is quadratic, so a gradient below tol = 1e-10 bounds the weight
    # error by tol / lambda_min, with lambda_min about 0.79 here: below 2e-10.
    np.testing.assert_allclose(ours.coef_, reference.coef_, atol=2e-10)
    assert ours.intercept_ == pytest.approx(reference.intercept_, abs=2e-10)


def test_lbfgs_with_gradient_below_tol_at_zero_does_not_move() -> None:
    model = LinearRegression(solver="lbfgs", tol=3.0, fit_intercept=False).fit(
        [[1], [2]], [1, 2]
    )

    # gradient at w = 0 is -(1*1 + 2*2) / 2 = -2.5, already below tol = 3
    np.testing.assert_array_equal(model.coef_, [0.0])
    assert model.n_iter_ == 0


def test_lbfgs_ignores_the_learning_rate() -> None:
    model = LinearRegression(solver="lbfgs", learning_rate=0.0, fit_intercept=False)

    model.fit([[1], [2]], [1, 2])

    np.testing.assert_allclose(model.coef_, [1.0])


def test_lbfgs_without_enough_iterations_warns() -> None:
    model = LinearRegression(solver="lbfgs", max_iter=1)

    message = (
        "L-BFGS did not converge within max_iter=1 iterations. "
        "Increase max_iter or scale the features."
    )
    with pytest.warns(ConvergenceWarning, match=re.escape(message)):
        model.fit([[0], [1], [2], [3], [4]], [1, 3, 5, 7, 9])

    assert model.n_iter_ == 1


@pytest.mark.skipif(
    "mutmut" in sys.modules, reason="mutmut's trampoline changes the call stack"
)
def test_lbfgs_warning_points_at_the_callers_fit_line() -> None:
    model = LinearRegression(solver="lbfgs", max_iter=1)

    with pytest.warns(ConvergenceWarning) as record:
        model.fit([[0], [1], [2], [3], [4]], [1, 3, 5, 7, 9])

    assert record[0].filename == __file__


def test_refit_with_lstsq_after_lbfgs_clears_n_iter() -> None:
    X = [[1], [2]]
    y = [0, 0]
    model = LinearRegression(solver="lbfgs").fit(X, y)
    assert model.n_iter_ == 0

    model.set_params(solver="lstsq").fit(X, y)

    assert not hasattr(model, "n_iter_")


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"max_iter": 0}, "max_iter must be >= 1, got 0."),
        ({"tol": -1.0}, "tol must be finite and >= 0, got -1.0."),
    ],
    ids=["max-iter", "tol"],
)
def test_lbfgs_with_invalid_hyperparameter_raises_value_error(
    params: dict[str, object], message: str
) -> None:
    model = LinearRegression(solver="lbfgs", **params)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match=re.escape(message)):
        model.fit([[1.0], [2.0]], [1.0, 2.0])


# --- SGD ---------------------------------------------------------------------


def test_batch_gradient_on_one_sample_uses_only_that_sample() -> None:
    X = np.array([[1.0], [2.0]])
    y = np.array([1.0, 2.0])

    gradient = _batch_gradient(np.array([0.25]), np.array([1]), X, y)

    # second sample only: residual = 0.5 - 2 = -1.5, gradient 2 * (-1.5) = -3
    np.testing.assert_allclose(gradient, [-3.0])


@pytest.mark.parametrize(
    "order",
    [np.arange(20), np.random.default_rng(0).permutation(20)],
    ids=["in-order", "shuffled"],
)
def test_batch_gradient_over_every_sample_is_exactly_the_full_gradient(
    order: np.ndarray,
) -> None:
    rng = np.random.default_rng(4)
    X = rng.normal(size=(20, 3))
    y = rng.normal(size=20)
    w = rng.normal(size=3)

    gradient = _batch_gradient(w, order, X, y)

    # Exact equality: a full batch must not differ even by rounding.
    np.testing.assert_array_equal(gradient, _gradient(w, X, y))


@pytest.mark.parametrize(
    "fit_intercept", [True, False], ids=["intercept", "no-intercept"]
)
@pytest.mark.parametrize("batch_size", [50, 1000], ids=["n-samples", "larger"])
def test_sgd_with_full_batches_equals_gradient_descent_exactly(
    batch_size: int, fit_intercept: bool
) -> None:
    rng = np.random.default_rng(2)
    X = rng.normal(size=(50, 3))
    y = X @ [1.5, -2.0, 0.5] + 3.0 + rng.normal(scale=0.5, size=50)
    sgd_model = LinearRegression(
        fit_intercept=fit_intercept,
        solver="sgd",
        learning_rate=0.1,
        max_iter=4,
        batch_size=batch_size,
        random_state=0,
    )
    gd_model = LinearRegression(
        fit_intercept=fit_intercept,
        solver="gradient_descent",
        learning_rate=0.1,
        max_iter=4,
    )

    with pytest.warns(ConvergenceWarning, match="SGD did not converge"):
        sgd_model.fit(X, y)
    with pytest.warns(ConvergenceWarning, match="Gradient descent did not"):
        gd_model.fit(X, y)

    np.testing.assert_array_equal(sgd_model.coef_, gd_model.coef_)
    assert sgd_model.intercept_ == gd_model.intercept_
    assert sgd_model.n_iter_ == 4


def test_sgd_with_batches_of_one_updates_the_weight_once_per_sample() -> None:
    model = LinearRegression(
        fit_intercept=False,
        solver="sgd",
        learning_rate=0.5,
        batch_size=1,
        max_iter=1,
    )

    with pytest.warns(ConvergenceWarning, match="did not converge"):
        model.fit([[1], [1]], [1, 1])

    # The samples are identical, so the shuffle cannot matter. Each gradient is
    # w - 1: the first step gives w = 0.5, the second 0.5 + 0.5 * 0.5 = 0.75.
    # One full batch would stop at 0.5.
    np.testing.assert_allclose(model.coef_, [0.75])


def test_sgd_with_the_same_seed_gives_identical_weights() -> None:
    rng = np.random.default_rng(2)
    X = rng.normal(size=(50, 3))
    y = X @ [1.5, -2.0, 0.5] + rng.normal(scale=0.5, size=50)

    first = LinearRegression(solver="sgd", batch_size=8, random_state=3).fit(X, y)
    second = LinearRegression(solver="sgd", batch_size=8, random_state=3).fit(X, y)

    np.testing.assert_array_equal(first.coef_, second.coef_)
    assert first.intercept_ == second.intercept_


def test_sgd_with_different_seeds_gives_different_weights_on_noisy_data() -> None:
    rng = np.random.default_rng(2)
    X = rng.normal(size=(50, 3))
    y = X @ [1.5, -2.0, 0.5] + rng.normal(scale=0.5, size=50)

    first = LinearRegression(solver="sgd", batch_size=8, random_state=3).fit(X, y)
    second = LinearRegression(solver="sgd", batch_size=8, random_state=4).fit(X, y)

    assert not np.array_equal(first.coef_, second.coef_)


def test_sgd_with_a_generator_matches_the_seed_that_built_it() -> None:
    rng = np.random.default_rng(2)
    X = rng.normal(size=(50, 3))
    y = X @ [1.5, -2.0, 0.5] + rng.normal(scale=0.5, size=50)

    seeded = LinearRegression(solver="sgd", batch_size=8, random_state=3).fit(X, y)
    generator = LinearRegression(
        solver="sgd", batch_size=8, random_state=np.random.default_rng(3)
    ).fit(X, y)

    np.testing.assert_array_equal(generator.coef_, seeded.coef_)


@pytest.mark.parametrize(
    "fit_intercept", [True, False], ids=["intercept", "no-intercept"]
)
def test_sgd_on_noiseless_data_recovers_the_generating_weights(
    fit_intercept: bool,
) -> None:
    rng = np.random.default_rng(2)
    X = rng.normal(size=(200, 3))
    intercept = 3.0 if fit_intercept else 0.0
    y = X @ [1.5, -2.0, 0.5] + intercept

    model = LinearRegression(
        fit_intercept=fit_intercept,
        solver="sgd",
        learning_rate=0.1,
        batch_size=10,
        tol=0.0,
        random_state=0,
    ).fit(X, y)

    # Every sample fits exactly at the solution, so all batch gradients vanish
    # there and the noise of SGD disappears: only rounding remains.
    np.testing.assert_allclose(model.coef_, [1.5, -2.0, 0.5], rtol=0, atol=1e-12)
    assert model.intercept_ == pytest.approx(intercept, abs=1e-12)


@pytest.mark.parametrize(
    "fit_intercept", [True, False], ids=["intercept", "no-intercept"]
)
def test_sgd_on_noisy_data_stays_close_to_sklearn(fit_intercept: bool) -> None:
    rng = np.random.default_rng(2)
    X = rng.normal(size=(200, 3))
    y = X @ [1.5, -2.0, 0.5] + 3.0 + rng.normal(scale=0.5, size=200)

    ours = LinearRegression(
        fit_intercept=fit_intercept,
        solver="sgd",
        learning_rate=0.01,
        batch_size=10,
        random_state=0,
    ).fit(X, y)
    reference = SklearnLinearRegression(fit_intercept=fit_intercept).fit(X, y)

    # A constant step keeps the weights moving around the minimum. With
    # independent batches their standard deviation would be about
    # sqrt(eta * var / (2 * batch)), where var is the residual variance: 0.011
    # with an intercept (var = 0.25), more without it. Shuffling each epoch
    # makes the noise much smaller: the observed differences are below 0.005.
    np.testing.assert_allclose(ours.coef_, reference.coef_, rtol=0, atol=0.01)
    assert ours.intercept_ == pytest.approx(reference.intercept_, abs=0.01)


def test_sgd_stops_after_n_iter_no_change_epochs_without_improvement() -> None:
    model = LinearRegression(solver="sgd", n_iter_no_change=3, fit_intercept=False)

    model.fit([[1], [2]], [0, 0])

    # The loss is 0 from the start. The first epoch has nothing to beat, so it
    # counts as an improvement; the next three do not.
    assert model.n_iter_ == 4


def test_sgd_with_a_large_tol_counts_small_gains_as_no_improvement() -> None:
    model = LinearRegression(
        solver="sgd", tol=100.0, n_iter_no_change=2, fit_intercept=False
    )

    model.fit([[1], [2]], [1, 2])

    # The loss starts below 100, so no later epoch can beat it by that much.
    assert model.n_iter_ == 3


def test_sgd_without_enough_epochs_warns() -> None:
    model = LinearRegression(solver="sgd", max_iter=3)

    message = (
        "SGD did not converge within max_iter=3 epochs. Increase max_iter, or "
        "lower learning_rate or tol, or scale the features."
    )
    with pytest.warns(ConvergenceWarning, match=re.escape(message)):
        model.fit([[0], [1], [2], [3], [4]], [1, 3, 5, 7, 9])

    assert model.n_iter_ == 3


def test_sgd_stopping_with_a_higher_loss_warns() -> None:
    model = LinearRegression(
        solver="sgd",
        learning_rate=0.9,
        n_iter_no_change=3,
        fit_intercept=False,
    )

    with pytest.warns(ConvergenceWarning, match="higher loss than it started with"):
        model.fit([[1], [2]], [1, 2])

    # The curvature is (1 + 4) / 2 = 2.5, so each step multiplies the
    # distance to the minimum w = 1 by 1 - 0.9 * 2.5 = -1.25: the loss
    # grows from the second epoch on. The first epoch counts as an
    # improvement (nothing to beat yet), then three do not.
    assert model.n_iter_ == 4
    np.testing.assert_allclose(model.coef_, [1 - 1.25**4])


def test_sgd_with_a_huge_learning_rate_raises_value_error() -> None:
    model = LinearRegression(solver="sgd", learning_rate=1e200)

    with pytest.raises(ValueError, match="SGD diverged"):
        model.fit([[0], [1], [2], [3], [4]], [1, 3, 5, 7, 9])


@pytest.mark.skipif(
    "mutmut" in sys.modules, reason="mutmut's trampoline changes the call stack"
)
def test_sgd_warning_points_at_the_callers_fit_line() -> None:
    model = LinearRegression(solver="sgd", max_iter=1)

    with pytest.warns(ConvergenceWarning) as record:
        model.fit([[0], [1], [2], [3], [4]], [1, 3, 5, 7, 9])

    assert record[0].filename == __file__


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
    model = LinearRegression(solver="sgd", **params)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match=re.escape(message)):
        model.fit([[1.0], [2.0]], [1.0, 2.0])


def test_other_solvers_ignore_the_sgd_hyperparameters() -> None:
    model = LinearRegression(batch_size=0, n_iter_no_change=0, random_state="x")  # type: ignore[arg-type]

    model.fit([[1.0], [2.0]], [1.0, 2.0])

    assert model.n_features_in_ == 1


@pytest.mark.parametrize("solver", ["lstsq"])
def test_refit_with_closed_form_after_sgd_clears_n_iter(solver: str) -> None:
    model = LinearRegression(solver="sgd").fit([[1], [2]], [0, 0])
    assert model.n_iter_ == 6  # one improving epoch and five without

    model.set_params(solver=solver).fit([[1], [2]], [0, 0])

    assert not hasattr(model, "n_iter_")


# --- Hyperparameters --------------------------------------------------------


def test_init_without_arguments_uses_documented_defaults() -> None:
    params = LinearRegression().get_params()

    assert params == {
        "fit_intercept": True,
        "solver": "lstsq",
        "learning_rate": 0.01,
        "max_iter": 1000,
        "tol": 1e-6,
        "batch_size": 32,
        "n_iter_no_change": 5,
        "random_state": None,
    }


def test_fit_with_zero_tol_is_accepted() -> None:
    # tol=0 is a valid (if demanding) stopping rule, so the boundary is allowed.
    model = LinearRegression(tol=0.0).fit([[0], [1]], [0, 1])

    assert model.n_features_in_ == 1


# --- Errors and edge cases --------------------------------------------------


@pytest.mark.parametrize(
    ("params", "message"),
    [
        (
            {"solver": "svd"},
            re.escape(
                "solver must be one of "
                "('lstsq', 'gradient_descent', 'lbfgs', 'sgd'), got 'svd'."
            ),
        ),
        ({"learning_rate": 0.0}, "learning_rate must be finite and > 0"),
        ({"max_iter": 0}, "max_iter must be >= 1"),
        ({"tol": -1.0}, "tol must be finite and >= 0"),
    ],
    ids=["solver", "learning-rate", "max-iter", "tol"],
)
def test_fit_with_invalid_hyperparameter_raises_value_error(
    params: dict[str, object], message: str
) -> None:
    model = LinearRegression(**params)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match=message):
        model.fit([[1.0], [2.0]], [1.0, 2.0])


def test_predict_before_fit_raises_not_fitted_error() -> None:
    with pytest.raises(NotFittedError, match="not fitted"):
        LinearRegression().predict([[1.0]])


def test_predict_with_wrong_number_of_features_raises_value_error() -> None:
    model = LinearRegression().fit([[0, 0], [1, 0], [0, 1]], [0, 1, 2])

    with pytest.raises(ValueError, match="X has 1 features"):
        model.predict([[1.0]])
