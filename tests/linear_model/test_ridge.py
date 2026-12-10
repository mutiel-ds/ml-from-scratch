"""Tests for mlfs.linear_model.Ridge."""

import re
import sys

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from scipy.optimize import approx_fprime
from sklearn.linear_model import Ridge as SklearnRidge

from mlfs._typing import FloatArray
from mlfs.exceptions import ConvergenceWarning, NotFittedError
from mlfs.linear_model import LinearRegression, Ridge
from mlfs.linear_model._ridge import (
    _batch_gradient,
    _gradient,
    _loss_and_gradient,
)
from mlfs.utils.estimator_checks import check_estimator

_CLOSED_FORM = ["solve", "lstsq"]

# --- Contract ---------------------------------------------------------------


@pytest.mark.parametrize(
    "estimator",
    [
        Ridge(),
        Ridge(fit_intercept=False),
        Ridge(alpha=0.0),
        Ridge(solver="lstsq"),
        Ridge(solver="gradient_descent", learning_rate=0.1, max_iter=5000, tol=1e-8),
        Ridge(solver="lbfgs"),
        Ridge(solver="lbfgs", fit_intercept=False),
        Ridge(solver="sgd", learning_rate=0.1, batch_size=8),
        Ridge(solver="sgd", learning_rate=0.1, batch_size=8, fit_intercept=False),
    ],
    ids=[
        "defaults",
        "no-intercept",
        "alpha-zero",
        "lstsq",
        "gradient-descent",
        "lbfgs",
        "lbfgs-no-int",
        "sgd",
        "sgd-no-int",
    ],
)
def test_ridge_satisfies_estimator_contract(estimator: Ridge) -> None:
    check_estimator(estimator)


# --- Known answers ----------------------------------------------------------


@pytest.mark.parametrize("solver", _CLOSED_FORM)
def test_fit_with_one_feature_shrinks_slope_towards_zero(solver: str) -> None:
    X = [[1], [2], [3]]
    y = [2, 4, 6]

    model = Ridge(alpha=2, solver=solver).fit(X, y)  # type: ignore[arg-type]

    # Centered: x_c = [-1, 0, 1], y_c = [-2, 0, 2], so
    # w = sum(x_c * y_c) / (sum(x_c**2) + alpha) = 4 / (2 + 2) = 1 (OLS gives 2).
    # Intercept: b = y_mean - x_mean * w = 4 - 2 * 1 = 2.
    np.testing.assert_allclose(model.coef_, [1])
    assert model.intercept_ == pytest.approx(2)


@pytest.mark.parametrize("solver", _CLOSED_FORM)
def test_fit_with_alpha_zero_on_exact_line_recovers_slope_and_intercept(
    solver: str,
) -> None:
    X = [[1], [2], [3]]
    y = [2, 5, 8]  # y = 3x - 1

    model = Ridge(alpha=0, solver=solver).fit(X, y)  # type: ignore[arg-type]

    # alpha = 0 is plain OLS: x_c = [-1, 0, 1], y_c = [-3, 0, 3], so
    # w = 6 / 2 = 3 and b = y_mean - x_mean * w = 5 - 2 * 3 = -1.
    np.testing.assert_allclose(model.coef_, [3])
    assert model.intercept_ == pytest.approx(-1)


@pytest.mark.parametrize("solver", _CLOSED_FORM)
def test_fit_with_fit_intercept_false_applies_penalty_without_centering(
    solver: str,
) -> None:
    X = [[1], [2]]
    y = [1, 2]

    model = Ridge(alpha=5, fit_intercept=False, solver=solver).fit(X, y)  # type: ignore[arg-type]

    # No centering: w = sum(x * y) / (sum(x**2) + alpha) = (1 + 4) / (1 + 4 + 5)
    # = 5 / 10 = 0.5, and the intercept stays 0.
    np.testing.assert_allclose(model.coef_, [0.5])
    assert model.intercept_ == pytest.approx(0)


@pytest.mark.parametrize("solver", _CLOSED_FORM)
def test_fit_with_collinear_features_and_alpha_returns_symmetric_weights(
    solver: str,
) -> None:
    X = [[1, 2], [2, 4], [3, 6]]  # second column is twice the first
    y = [1, 2, 3]

    model = Ridge(alpha=30.0, fit_intercept=False, solver=solver).fit(X, y)  # type: ignore[arg-type]

    # X^T X = [[14, 28], [28, 56]], X^T y = [14, 28]. The solution has the form
    # w = t * (1, 2), and the first row of (X^T X + alpha I) w = X^T y gives
    # (14 + 56) t + alpha t = 14, so t = 14 / (70 + 30) = 0.14.
    np.testing.assert_allclose(model.coef_, [0.14, 0.28])


def test_fit_with_lstsq_alpha_zero_and_collinear_features_returns_min_norm() -> None:
    X = [[1, 2], [2, 4], [3, 6]]
    y = [1, 2, 3]

    model = Ridge(alpha=0.0, fit_intercept=False, solver="lstsq").fit(X, y)

    # Same system as above with alpha = 0: t = 14 / 70 = 0.2, so w = (0.2, 0.4),
    # which is also the minimum-norm solution of w1 + 2*w2 = 1.
    np.testing.assert_allclose(model.coef_, [0.2, 0.4], atol=1e-12)


def test_fit_with_identical_rows_returns_zero_weight_and_mean_of_y() -> None:
    model = Ridge(alpha=1.0).fit([[1], [1], [1]], [1, 2, 6])

    # centered X = 0, so w = 0 whatever alpha is; b = mean(y) = 3
    np.testing.assert_allclose(model.coef_, [0.0], atol=1e-12)
    assert model.intercept_ == pytest.approx(3.0)


def test_fit_with_single_sample_and_intercept_returns_zero_weight() -> None:
    model = Ridge().fit([[5]], [3])

    # Centering makes X all zeros, so the weight is 0 and b = mean(y) = 3.
    np.testing.assert_allclose(model.coef_, [0.0], atol=1e-12)
    assert model.intercept_ == pytest.approx(3.0)


def test_predict_after_fit_returns_weights_times_x_plus_intercept() -> None:
    # Same data as test_fit_with_one_feature_shrinks_slope_towards_zero:
    # w = 1, b = 2, so y_pred = x + 2.
    model = Ridge(alpha=2.0).fit([[1], [2], [3]], [2, 4, 6])

    y_pred = model.predict([[0], [10]])

    np.testing.assert_allclose(y_pred, [2.0, 12.0])


# --- Reference: scikit-learn ------------------------------------------------


@pytest.mark.parametrize("fit_intercept", [True, False], ids=["intercept", "no-int"])
@pytest.mark.parametrize("solver", _CLOSED_FORM)
@pytest.mark.parametrize("alpha", [0.1, 1.0, 50.0])
def test_fit_matches_sklearn_on_noisy_data(
    alpha: float, solver: str, fit_intercept: bool
) -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 3))
    y = X @ [1.5, -2.0, 0.5] + 3.0 + rng.normal(scale=0.5, size=50)

    ours = Ridge(alpha=alpha, solver=solver, fit_intercept=fit_intercept).fit(X, y)  # type: ignore[arg-type]
    reference = SklearnRidge(alpha=alpha, fit_intercept=fit_intercept).fit(X, y)

    np.testing.assert_allclose(ours.coef_, reference.coef_, rtol=1e-7)
    np.testing.assert_allclose(ours.intercept_, reference.intercept_, rtol=1e-7)
    np.testing.assert_allclose(ours.predict(X), reference.predict(X), rtol=1e-7)


@pytest.mark.parametrize("fit_intercept", [True, False], ids=["intercept", "no-int"])
def test_gradient_descent_matches_sklearn_on_noisy_data(fit_intercept: bool) -> None:
    rng = np.random.default_rng(2)
    X = rng.normal(size=(50, 3))
    y = X @ [1.5, -2.0, 0.5] + 3.0 + rng.normal(scale=0.5, size=50)
    gd = Ridge(
        alpha=5.0,
        fit_intercept=fit_intercept,
        solver="gradient_descent",
        learning_rate=0.1,
        max_iter=50_000,
        tol=1e-12,
    ).fit(X, y)

    reference = SklearnRidge(alpha=5.0, fit_intercept=fit_intercept).fit(X, y)

    # Iterative solver: it stops when the gradient is below 1e-12, so the
    # weights agree with the closed form to roughly 1e-12 / lambda_min.
    np.testing.assert_allclose(gd.coef_, reference.coef_, atol=1e-8)
    assert gd.intercept_ == pytest.approx(reference.intercept_, abs=1e-8)


# --- Properties -------------------------------------------------------------

# A fixed, well-conditioned X: Hypothesis varies the targets, not the design
# matrix, so failures reflect the properties and not ill-conditioning.
_X_FIXED = np.random.default_rng(1).normal(size=(20, 3))
_bounded = st.floats(min_value=-10, max_value=10, allow_nan=False)
_targets = hnp.arrays(np.float64, 20, elements=_bounded)
_alphas = st.floats(min_value=0.0, max_value=100.0)

# Round-off is about 1e-15 times the data magnitude (<= ~100) times the
# conditioning of X, hence an absolute tolerance of 1e-8.
_ATOL = 1e-8


@given(y=_targets, alpha=_alphas, extra=st.floats(min_value=0.0, max_value=100.0))
def test_fit_with_larger_alpha_never_increases_coef_norm(
    y: FloatArray, alpha: float, extra: float
) -> None:
    smaller = Ridge(alpha=alpha).fit(_X_FIXED, y)

    larger = Ridge(alpha=alpha + extra).fit(_X_FIXED, y)

    # The penalized solution norm is monotonically non-increasing in alpha;
    # the slack only absorbs round-off.
    assert np.linalg.norm(larger.coef_) <= np.linalg.norm(smaller.coef_) + _ATOL


@given(y=_targets)
@pytest.mark.parametrize("solver", _CLOSED_FORM)
def test_fit_with_alpha_zero_matches_linear_regression(
    solver: str, y: FloatArray
) -> None:
    ridge = Ridge(alpha=0.0, solver=solver).fit(_X_FIXED, y)  # type: ignore[arg-type]

    ols = LinearRegression().fit(_X_FIXED, y)

    np.testing.assert_allclose(ridge.coef_, ols.coef_, atol=_ATOL)
    assert ridge.intercept_ == pytest.approx(ols.intercept_, abs=_ATOL)


@given(y=_targets, d=_bounded, alpha=_alphas)
def test_fit_shifting_targets_shifts_only_the_intercept(
    y: FloatArray, d: float, alpha: float
) -> None:
    base = Ridge(alpha=alpha).fit(_X_FIXED, y)

    shifted = Ridge(alpha=alpha).fit(_X_FIXED, y + d)

    # The intercept is not penalized, so a constant shift of y moves only it.
    np.testing.assert_allclose(shifted.coef_, base.coef_, atol=_ATOL)
    assert shifted.intercept_ == pytest.approx(base.intercept_ + d, abs=_ATOL)


def test_fit_with_a_large_target_offset_keeps_the_weights_precise() -> None:
    # The intercept is not penalized, so adding 1e9 to y must leave the
    # weights unchanged. Centering y removes the offset before solving;
    # without it, rounding errors of values near 1e9 (about 2e-7 each) leak
    # into the weights, about 100 times more than with centering.
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 3))
    y = X @ np.array([1.0, -2.0, 0.5])
    base = Ridge(alpha=1.0).fit(X, y)

    shifted = Ridge(alpha=1.0).fit(X, y + 1e9)

    np.testing.assert_allclose(shifted.coef_, base.coef_, rtol=0, atol=3e-8)


@given(y=_targets, alpha=_alphas)
def test_fit_solve_and_lstsq_agree(y: FloatArray, alpha: float) -> None:
    via_solve = Ridge(alpha=alpha, solver="solve").fit(_X_FIXED, y)

    via_lstsq = Ridge(alpha=alpha, solver="lstsq").fit(_X_FIXED, y)

    np.testing.assert_allclose(via_solve.coef_, via_lstsq.coef_, atol=_ATOL)


def test_fit_does_not_modify_the_callers_arrays() -> None:
    rng = np.random.default_rng(3)
    X = rng.normal(size=(10, 2))
    y = rng.normal(size=10)
    X_before, y_before = X.copy(), y.copy()

    Ridge().fit(X, y)

    np.testing.assert_array_equal(X, X_before)
    np.testing.assert_array_equal(y, y_before)


# --- Gradient descent -------------------------------------------------------
# Hand-checkable setup used by several tests: X = [[1], [2]], y = [1, 2],
# fit_intercept=False, alpha = 1, learning_rate = 0.1, n = 2.
# gradient(w) = (X^T (X w - y) + alpha * w) / n


def test_gradient_descent_with_one_iteration_warns_and_returns_partial_solution() -> (
    None
):
    with pytest.warns(ConvergenceWarning, match="did not converge"):
        model = Ridge(
            alpha=1.0,
            solver="gradient_descent",
            learning_rate=0.1,
            max_iter=1,
            fit_intercept=False,
        ).fit([[1], [2]], [1, 2])

    # gradient at w = 0: (-(1*1 + 2*2) + 1*0) / 2 = -2.5
    # one update: w = 0 - 0.1 * (-2.5) = 0.25
    np.testing.assert_allclose(model.coef_, [0.25])
    assert model.n_iter_ == 1


def test_gradient_descent_with_two_iterations_includes_the_penalty_term() -> None:
    with pytest.warns(ConvergenceWarning, match="did not converge"):
        model = Ridge(
            alpha=1.0,
            solver="gradient_descent",
            learning_rate=0.1,
            max_iter=2,
            fit_intercept=False,
        ).fit([[1], [2]], [1, 2])

    # after the first update w = 0.25
    # residuals at w = 0.25: [0.25 - 1, 0.5 - 2] = [-0.75, -1.5]
    #   X^T residuals = 1*(-0.75) + 2*(-1.5) = -3.75
    #   plus alpha * w = 0.25 -> -3.5; divided by n = 2 -> -1.75
    # second update: w = 0.25 - 0.1 * (-1.75) = 0.425
    # (without the penalty term it would be 0.4375, as in LinearRegression)
    np.testing.assert_allclose(model.coef_, [0.425])
    assert model.n_iter_ == 2


def test_gradient_descent_with_zero_gradient_returns_zero_weight_and_no_warning() -> (
    None
):
    # No pytest.warns here: pyproject.toml sets filterwarnings = ["error"], so
    # a ConvergenceWarning would turn into an exception and fail this test.
    model = Ridge(
        solver="gradient_descent", learning_rate=0.1, fit_intercept=False
    ).fit([[1], [2]], [0, 0])

    # gradient at w = 0 is 0, below tol, so it stops before the first update
    np.testing.assert_allclose(model.coef_, [0.0], atol=1e-12)
    assert model.n_iter_ == 0


def test_gradient_descent_with_gradient_norm_equal_to_tol_keeps_going() -> None:
    model = Ridge(
        alpha=1.0,
        solver="gradient_descent",
        learning_rate=0.1,
        max_iter=1,
        tol=2.5,
        fit_intercept=False,
    ).fit([[1], [2]], [1, 2])

    # gradient at w = 0 is -2.5, norm 2.5 == tol, so a strict "<" does not stop;
    # one update gives w = 0.25 and the new gradient has norm 1.75 < 2.5.
    np.testing.assert_allclose(model.coef_, [0.25])
    assert model.n_iter_ == 1


def test_gradient_descent_with_too_large_learning_rate_raises_value_error() -> None:
    model = Ridge(solver="gradient_descent", learning_rate=10.0)

    message = (
        "Gradient descent diverged: the weights are not finite. "
        "Use a smaller learning_rate or scale the features."
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        model.fit([[0], [1], [2], [3], [4]], [1, 3, 5, 7, 9])


def test_gradient_descent_without_enough_iterations_warns() -> None:
    model = Ridge(solver="gradient_descent", max_iter=3)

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
    model = Ridge(solver="gradient_descent", max_iter=3)

    with pytest.warns(ConvergenceWarning) as record:
        model.fit([[0], [1], [2], [3], [4]], [1, 3, 5, 7, 9])

    # stacklevel=3 blames the line that called fit (this file), not the
    # library's internals.
    assert record[0].filename == __file__


@pytest.mark.parametrize("solver", _CLOSED_FORM)
def test_refit_with_closed_form_after_gradient_descent_clears_n_iter(
    solver: str,
) -> None:
    X = [[1], [2]]
    y = [0, 0]  # zero gradient at w = 0, so gradient descent stops with n_iter_ = 0
    model = Ridge(solver="gradient_descent").fit(X, y)
    assert model.n_iter_ == 0

    model.set_params(solver=solver).fit(X, y)

    assert not hasattr(model, "n_iter_")


@pytest.mark.parametrize("solver", _CLOSED_FORM)
def test_fit_with_closed_form_solver_does_not_set_n_iter(solver: str) -> None:
    model = Ridge(solver=solver).fit([[0], [1]], [0, 1])  # type: ignore[arg-type]

    assert not hasattr(model, "n_iter_")


# --- L-BFGS -----------------------------------------------------------------


def test_loss_and_gradient_on_two_samples_returns_hand_computed_values() -> None:
    X = np.array([[1.0], [2.0]])
    y = np.array([1.0, 2.0])

    loss, gradient = _loss_and_gradient(np.array([0.25]), X, y, alpha=2.0)

    # residuals = [0.25 - 1, 0.5 - 2] = [-0.75, -1.5]
    # loss = (0.5625 + 2.25 + 2 * 0.0625) / (2 * 2) = 2.9375 / 4 = 0.734375
    # gradient = (1*(-0.75) + 2*(-1.5) + 2 * 0.25) / 2 = -3.25 / 2 = -1.625
    assert loss == pytest.approx(0.734375)
    np.testing.assert_allclose(gradient, [-1.625])


def test_gradient_matches_finite_differences_of_the_loss() -> None:
    rng = np.random.default_rng(4)
    X = rng.normal(size=(20, 3))
    y = rng.normal(size=20)
    w = rng.normal(size=3)

    gradient = _gradient(w, X, y, alpha=5.0)
    numeric = approx_fprime(w, lambda v: _loss_and_gradient(v, X, y, alpha=5.0)[0])

    # Forward differences with a step of about 1.5e-8 are only accurate to
    # roughly 1e-7.
    np.testing.assert_allclose(gradient, numeric, atol=1e-6)


def test_lbfgs_with_one_iteration_warns_and_returns_first_step() -> None:
    model = Ridge(alpha=1.0, solver="lbfgs", max_iter=1, fit_intercept=False)

    message = (
        "L-BFGS did not converge within max_iter=1 iterations. "
        "Increase max_iter or scale the features."
    )
    with pytest.warns(ConvergenceWarning, match=re.escape(message)):
        model.fit([[1], [2]], [1, 2])

    # gradient at w = 0 is -2.5. The first trial step moves by at most 1, to
    # w = 1, which lowers the loss from 1.25 to 0.25 and is accepted.
    np.testing.assert_allclose(model.coef_, [1.0])
    assert model.n_iter_ == 1


def test_lbfgs_on_one_feature_reaches_the_minimum_in_two_iterations() -> None:
    model = Ridge(alpha=1.0, solver="lbfgs", fit_intercept=False).fit(
        [[1], [2]], [1, 2]
    )

    # w = sum(x * y) / (sum(x**2) + alpha) = 5 / 6. In one dimension the second
    # step uses the exact curvature of the quadratic loss.
    np.testing.assert_allclose(model.coef_, [5.0 / 6.0])
    assert model.n_iter_ == 2


@pytest.mark.parametrize("fit_intercept", [True, False], ids=["intercept", "no-int"])
def test_lbfgs_with_alpha_zero_on_exact_plane_recovers_generating_weights(
    fit_intercept: bool,
) -> None:
    # The columns sum to zero, so centering changes nothing but the intercept.
    X = [[-1, -1], [1, -1], [-1, 1], [1, 1]]
    y = [1, 5, -5, -1]  # y = 2*x1 - 3*x2

    model = Ridge(
        alpha=0.0, solver="lbfgs", fit_intercept=fit_intercept, tol=1e-10
    ).fit(X, y)

    # X^T X / n is the identity, so the weight error is at most tol = 1e-10.
    np.testing.assert_allclose(model.coef_, [2.0, -3.0], atol=1e-10)
    assert model.intercept_ == pytest.approx(0.0, abs=1e-10)


def test_lbfgs_on_exact_line_with_intercept_recovers_slope_and_intercept() -> None:
    model = Ridge(alpha=0.0, solver="lbfgs", tol=1e-10).fit(
        [[1], [2], [3]], [2, 5, 8]
    )  # y = 3x - 1

    # lambda_min = 2/3, so the weight error is below 2e-10.
    np.testing.assert_allclose(model.coef_, [3.0], atol=2e-10)
    # b = mean(y) - mean(x) * w doubles the weight error.
    assert model.intercept_ == pytest.approx(-1.0, abs=4e-10)


@pytest.mark.parametrize("solver", [*_CLOSED_FORM, "sklearn"])
@pytest.mark.parametrize("fit_intercept", [True, False], ids=["intercept", "no-int"])
def test_lbfgs_matches_closed_form_on_noisy_data(
    fit_intercept: bool, solver: str
) -> None:
    rng = np.random.default_rng(2)
    X = rng.normal(size=(50, 3))
    y = X @ [1.5, -2.0, 0.5] + 3.0 + rng.normal(scale=0.5, size=50)
    references = {
        "solve": Ridge(alpha=5.0, fit_intercept=fit_intercept, solver="solve"),
        "lstsq": Ridge(alpha=5.0, fit_intercept=fit_intercept, solver="lstsq"),
        "sklearn": SklearnRidge(alpha=5.0, fit_intercept=fit_intercept),
    }

    ours = Ridge(alpha=5.0, fit_intercept=fit_intercept, solver="lbfgs", tol=1e-10).fit(
        X, y
    )
    reference = references[solver].fit(X, y)

    # The loss is quadratic, so a gradient below tol = 1e-10 bounds the weight
    # error by tol / lambda_min, with lambda_min about 0.89 here: below 2e-10.
    np.testing.assert_allclose(ours.coef_, reference.coef_, atol=2e-10)
    assert ours.intercept_ == pytest.approx(reference.intercept_, abs=2e-10)


def test_lbfgs_with_gradient_below_tol_at_zero_does_not_move() -> None:
    model = Ridge(solver="lbfgs", tol=3.0, fit_intercept=False).fit([[1], [2]], [1, 2])

    # gradient at w = 0 is -2.5, already below tol = 3
    np.testing.assert_array_equal(model.coef_, [0.0])
    assert model.n_iter_ == 0


def test_lbfgs_ignores_the_learning_rate() -> None:
    model = Ridge(solver="lbfgs", learning_rate=0.0, fit_intercept=False)

    model.fit([[1], [2]], [1, 2])

    np.testing.assert_allclose(model.coef_, [5.0 / 6.0])


@pytest.mark.skipif(
    "mutmut" in sys.modules, reason="mutmut's trampoline changes the call stack"
)
def test_lbfgs_warning_points_at_the_callers_fit_line() -> None:
    model = Ridge(solver="lbfgs", max_iter=1)

    with pytest.warns(ConvergenceWarning) as record:
        model.fit([[0], [1], [2], [3], [4]], [1, 3, 5, 7, 9])

    assert record[0].filename == __file__


@pytest.mark.parametrize("solver", _CLOSED_FORM)
def test_refit_with_closed_form_after_lbfgs_clears_n_iter(solver: str) -> None:
    X = [[1], [2]]
    y = [0, 0]
    model = Ridge(solver="lbfgs").fit(X, y)
    assert model.n_iter_ == 0

    model.set_params(solver=solver).fit(X, y)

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
    model = Ridge(solver="lbfgs", **params)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match=re.escape(message)):
        model.fit([[1.0], [2.0]], [1.0, 2.0])


# --- SGD ---------------------------------------------------------------------


def test_batch_gradient_on_one_sample_keeps_the_full_data_penalty() -> None:
    X = np.array([[1.0], [2.0]])
    y = np.array([1.0, 2.0])

    gradient = _batch_gradient(np.array([0.25]), np.array([1]), X, y, alpha=2.0)

    # second sample only: residual = 0.5 - 2 = -1.5, data term 2 * (-1.5) = -3.
    # The penalty is divided by n = 2, not by the batch size 1:
    # 2 * 0.25 / 2 = 0.25. Total -2.75 (it would be -2.5 with |B|).
    np.testing.assert_allclose(gradient, [-2.75])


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

    gradient = _batch_gradient(w, order, X, y, alpha=3.0)

    # Exact equality (penalty included): a full batch must not differ even by rounding.
    np.testing.assert_array_equal(gradient, _gradient(w, X, y, alpha=3.0))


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
    sgd_model = Ridge(
        alpha=5.0,
        fit_intercept=fit_intercept,
        solver="sgd",
        learning_rate=0.1,
        max_iter=4,
        batch_size=batch_size,
        random_state=0,
    )
    gd_model = Ridge(
        alpha=5.0,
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
    model = Ridge(
        alpha=2.0,
        fit_intercept=False,
        solver="sgd",
        learning_rate=0.25,
        batch_size=1,
        max_iter=1,
    )

    with pytest.warns(ConvergenceWarning, match="did not converge"):
        model.fit([[1], [1]], [1, 1])

    # The samples are identical, so the shuffle cannot matter. Each gradient is
    # (w - 1) + 2 * w / 2 = 2w - 1. From w = 0 the first step gives 0.25, and
    # the second, with gradient -0.5, gives 0.375.
    np.testing.assert_allclose(model.coef_, [0.375])


def test_sgd_with_the_same_seed_gives_identical_weights() -> None:
    rng = np.random.default_rng(2)
    X = rng.normal(size=(50, 3))
    y = X @ [1.5, -2.0, 0.5] + rng.normal(scale=0.5, size=50)

    first = Ridge(solver="sgd", batch_size=8, random_state=3).fit(X, y)
    second = Ridge(solver="sgd", batch_size=8, random_state=3).fit(X, y)

    np.testing.assert_array_equal(first.coef_, second.coef_)
    assert first.intercept_ == second.intercept_


def test_sgd_with_different_seeds_gives_different_weights_on_noisy_data() -> None:
    rng = np.random.default_rng(2)
    X = rng.normal(size=(50, 3))
    y = X @ [1.5, -2.0, 0.5] + rng.normal(scale=0.5, size=50)

    first = Ridge(solver="sgd", batch_size=8, random_state=3).fit(X, y)
    second = Ridge(solver="sgd", batch_size=8, random_state=4).fit(X, y)

    assert not np.array_equal(first.coef_, second.coef_)


def test_sgd_with_a_generator_matches_the_seed_that_built_it() -> None:
    rng = np.random.default_rng(2)
    X = rng.normal(size=(50, 3))
    y = X @ [1.5, -2.0, 0.5] + rng.normal(scale=0.5, size=50)

    seeded = Ridge(solver="sgd", batch_size=8, random_state=3).fit(X, y)
    generator = Ridge(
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

    model = Ridge(
        alpha=0.0,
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

    ours = Ridge(
        alpha=5.0,
        fit_intercept=fit_intercept,
        solver="sgd",
        learning_rate=0.01,
        batch_size=10,
        random_state=0,
    ).fit(X, y)
    reference = SklearnRidge(alpha=5.0, fit_intercept=fit_intercept).fit(X, y)

    # A constant step keeps the weights moving around the minimum. With
    # independent batches their standard deviation would be about
    # sqrt(eta * var / (2 * batch)), where var is the residual variance: 0.011
    # with an intercept (var = 0.25), more without it. Shuffling each epoch
    # makes the noise much smaller: the observed differences are below 0.005.
    np.testing.assert_allclose(ours.coef_, reference.coef_, rtol=0, atol=0.01)
    assert ours.intercept_ == pytest.approx(reference.intercept_, abs=0.01)


def test_sgd_stops_after_n_iter_no_change_epochs_without_improvement() -> None:
    model = Ridge(solver="sgd", n_iter_no_change=3, fit_intercept=False)

    model.fit([[1], [2]], [0, 0])

    # The loss is 0 from the start. The first epoch has nothing to beat, so it
    # counts as an improvement; the next three do not.
    assert model.n_iter_ == 4


def test_sgd_with_a_large_tol_counts_small_gains_as_no_improvement() -> None:
    model = Ridge(solver="sgd", tol=100.0, n_iter_no_change=2, fit_intercept=False)

    model.fit([[1], [2]], [1, 2])

    # The loss starts below 100, so no later epoch can beat it by that much.
    assert model.n_iter_ == 3


def test_sgd_without_enough_epochs_warns() -> None:
    model = Ridge(solver="sgd", max_iter=3)

    message = (
        "SGD did not converge within max_iter=3 epochs. Increase max_iter, or "
        "lower learning_rate or tol, or scale the features."
    )
    with pytest.warns(ConvergenceWarning, match=re.escape(message)):
        model.fit([[0], [1], [2], [3], [4]], [1, 3, 5, 7, 9])

    assert model.n_iter_ == 3


def test_sgd_stopping_with_a_higher_loss_warns() -> None:
    model = Ridge(
        alpha=1.0,
        solver="sgd",
        learning_rate=0.75,
        n_iter_no_change=3,
        fit_intercept=False,
    )

    with pytest.warns(ConvergenceWarning, match="higher loss than it started with"):
        model.fit([[1], [2]], [1, 2])

    # The curvature is (5 + alpha) / 2 = 3, so each step multiplies the
    # distance to the minimum 5/6 by 1 - 0.75 * 3 = -1.25: the loss grows
    # from the second epoch on. The first epoch counts as an improvement
    # (nothing to beat yet), then three do not.
    assert model.n_iter_ == 4
    np.testing.assert_allclose(model.coef_, [5 / 6 * (1 - 1.25**4)])


def test_sgd_with_a_huge_learning_rate_raises_value_error() -> None:
    model = Ridge(solver="sgd", learning_rate=1e200)

    with pytest.raises(ValueError, match="SGD diverged"):
        model.fit([[0], [1], [2], [3], [4]], [1, 3, 5, 7, 9])


@pytest.mark.skipif(
    "mutmut" in sys.modules, reason="mutmut's trampoline changes the call stack"
)
def test_sgd_warning_points_at_the_callers_fit_line() -> None:
    model = Ridge(solver="sgd", max_iter=1)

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
    model = Ridge(solver="sgd", **params)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match=re.escape(message)):
        model.fit([[1.0], [2.0]], [1.0, 2.0])


def test_other_solvers_ignore_the_sgd_hyperparameters() -> None:
    model = Ridge(batch_size=0, n_iter_no_change=0, random_state="x")  # type: ignore[arg-type]

    model.fit([[1.0], [2.0]], [1.0, 2.0])

    assert model.n_features_in_ == 1


@pytest.mark.parametrize("solver", ["solve", "lstsq"])
def test_refit_with_closed_form_after_sgd_clears_n_iter(solver: str) -> None:
    model = Ridge(solver="sgd").fit([[1], [2]], [0, 0])
    assert model.n_iter_ == 6  # one improving epoch and five without

    model.set_params(solver=solver).fit([[1], [2]], [0, 0])

    assert not hasattr(model, "n_iter_")


# --- Hyperparameters --------------------------------------------------------


def test_init_without_arguments_uses_documented_defaults() -> None:
    params = Ridge().get_params()

    assert params == {
        "alpha": 1.0,
        "fit_intercept": True,
        "solver": "solve",
        "learning_rate": 0.01,
        "max_iter": 1000,
        "tol": 1e-6,
        "batch_size": 32,
        "n_iter_no_change": 5,
        "random_state": None,
    }


def test_fit_with_zero_alpha_is_accepted() -> None:
    # alpha=0 is plain least squares, so the boundary must be allowed.
    model = Ridge(alpha=0.0).fit([[0], [1]], [0, 1])

    assert model.n_features_in_ == 1


def test_fit_with_zero_tol_is_accepted() -> None:
    model = Ridge(tol=0.0).fit([[0], [1]], [0, 1])

    assert model.n_features_in_ == 1


# --- Errors and edge cases --------------------------------------------------


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"alpha": -1.0}, "alpha must be finite and >= 0"),
        ({"alpha": float("nan")}, "alpha must be finite and >= 0"),
        ({"alpha": float("inf")}, "alpha must be finite and >= 0"),
        (
            {"solver": "svd"},
            re.escape(
                "solver must be one of "
                "('solve', 'lstsq', 'gradient_descent', 'lbfgs', 'sgd'), got 'svd'."
            ),
        ),
        ({"learning_rate": 0.0}, "learning_rate must be finite and > 0"),
        ({"max_iter": 0}, "max_iter must be >= 1"),
        ({"tol": -1.0}, "tol must be finite and >= 0"),
    ],
    ids=["alpha-negative", "alpha-nan", "alpha-inf", "solver", "lr", "max-iter", "tol"],
)
def test_fit_with_invalid_hyperparameter_raises_value_error(
    params: dict[str, object], message: str
) -> None:
    model = Ridge(**params)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match=message):
        model.fit([[1.0], [2.0]], [1.0, 2.0])


def test_fit_with_solve_alpha_zero_and_collinear_features_raises_value_error() -> None:
    model = Ridge(alpha=0.0, solver="solve", fit_intercept=False)

    message = (
        "The regularized normal equation is singular. Use alpha > 0 or solver='lstsq'."
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        model.fit([[1, 2], [2, 4], [3, 6]], [1, 2, 3])


def test_predict_before_fit_raises_not_fitted_error() -> None:
    with pytest.raises(NotFittedError, match="not fitted"):
        Ridge().predict([[1.0]])


def test_predict_with_wrong_number_of_features_raises_value_error() -> None:
    model = Ridge().fit([[0, 0], [1, 0], [0, 1]], [0, 1, 2])

    with pytest.raises(ValueError, match="X has 1 features"):
        model.predict([[1.0]])
