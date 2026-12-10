"""Tests for mlfs.utils._optimize."""

import re
import sys
from collections.abc import Callable

import numpy as np
import pytest
from scipy.optimize import minimize, rosen, rosen_der

from mlfs._typing import FloatArray, NDArray
from mlfs.exceptions import ConvergenceWarning
from mlfs.utils._optimize import (
    _interpolate,
    _line_search,
    check_gradient_descent_params,
    check_lbfgs_params,
    check_sgd_params,
    gradient_descent,
    lbfgs,
    sgd,
)


def _exactly(message: str) -> str:
    """Pattern that matches the whole message and nothing else."""
    return "^" + re.escape(message) + "$"


# Hand-checkable loss used throughout: L(theta) = 1/2 * (theta - 3)^2, so the
# gradient is theta - 3 and the minimum is theta = 3.


def _gradient_towards_three(theta: FloatArray) -> FloatArray:
    return theta - 3.0


# --- gradient_descent: known answers ----------------------------------------


def test_gradient_descent_with_unit_step_reaches_minimum_in_one_update() -> None:
    params, n_iter = gradient_descent(
        _gradient_towards_three, np.zeros(1), learning_rate=1.0, max_iter=10, tol=1e-6
    )

    # gradient at 0 is -3; theta = 0 - 1 * (-3) = 3, where the gradient is 0
    np.testing.assert_allclose(params, [3.0])
    assert n_iter == 1


def test_gradient_descent_with_half_step_halves_the_distance_each_update() -> None:
    with pytest.warns(ConvergenceWarning):
        params, n_iter = gradient_descent(
            _gradient_towards_three,
            np.zeros(1),
            learning_rate=0.5,
            max_iter=2,
            tol=1e-6,
        )

    # theta_1 = 0 - 0.5 * (0 - 3) = 1.5; theta_2 = 1.5 - 0.5 * (1.5 - 3) = 2.25
    np.testing.assert_allclose(params, [2.25])
    assert n_iter == 2


def test_gradient_descent_updates_every_parameter_independently() -> None:
    params, _ = gradient_descent(
        _gradient_towards_three,
        np.array([1.0, 5.0]),
        learning_rate=1.0,
        max_iter=10,
        tol=1e-6,
    )

    # each component jumps to 3 in one unit step, from below and from above
    np.testing.assert_allclose(params, [3.0, 3.0])


def test_gradient_descent_starting_at_the_minimum_makes_no_update() -> None:
    params, n_iter = gradient_descent(
        _gradient_towards_three,
        np.array([3.0]),
        learning_rate=0.1,
        max_iter=10,
        tol=1e-6,
    )

    np.testing.assert_allclose(params, [3.0])
    assert n_iter == 0


def test_gradient_descent_with_gradient_norm_equal_to_tol_keeps_going() -> None:
    params, n_iter = gradient_descent(
        _gradient_towards_three, np.zeros(1), learning_rate=1.0, max_iter=10, tol=3.0
    )

    # gradient norm at 0 is exactly 3 == tol: a strict "<" must not stop there
    np.testing.assert_allclose(params, [3.0])
    assert n_iter == 1


def test_gradient_descent_checks_the_parameters_after_the_last_update() -> None:
    # Converges exactly on the only allowed update, so there must be no
    # warning (filterwarnings = ["error"] would turn one into a failure).
    params, n_iter = gradient_descent(
        _gradient_towards_three, np.zeros(1), learning_rate=1.0, max_iter=1, tol=1e-6
    )

    np.testing.assert_allclose(params, [3.0])
    assert n_iter == 1


def test_gradient_descent_does_not_modify_initial() -> None:
    initial = np.array([3.0])

    params, _ = gradient_descent(
        _gradient_towards_three, initial, learning_rate=1.0, max_iter=10, tol=1e-6
    )
    params[0] = 99.0

    # returned at once (no update), yet it must still be a separate array
    np.testing.assert_array_equal(initial, [3.0])


# --- gradient_descent: failure modes ----------------------------------------


def test_gradient_descent_without_enough_iterations_warns() -> None:
    message = (
        "Gradient descent did not converge within max_iter=2 iterations. "
        "Increase max_iter or learning_rate, or scale the features."
    )
    with pytest.warns(ConvergenceWarning, match=_exactly(message)):
        gradient_descent(
            _gradient_towards_three,
            np.zeros(1),
            learning_rate=0.5,
            max_iter=2,
            tol=1e-6,
        )


def test_gradient_descent_with_too_large_learning_rate_raises_value_error() -> None:
    # With learning_rate = 3 the distance to the minimum doubles in size and
    # flips sign each update (theta - 3 -> -2 * (theta - 3)), so it overflows.
    message = (
        "Gradient descent diverged: the weights are not finite. "
        "Use a smaller learning_rate or scale the features."
    )
    with pytest.raises(ValueError, match=_exactly(message)):
        gradient_descent(
            _gradient_towards_three,
            np.zeros(1),
            learning_rate=3.0,
            max_iter=10_000,
            tol=1e-6,
        )


def _fit_like_an_estimator() -> None:
    """Stand-in for an estimator's ``fit``, which calls the helper directly."""
    gradient_descent(
        _gradient_towards_three, np.zeros(1), learning_rate=0.5, max_iter=1, tol=1e-6
    )


# mutmut wraps every function in a trampoline, which adds a stack frame and so
# shifts where stacklevel points. The test is only meaningful without it.
@pytest.mark.skipif(
    "mutmut" in sys.modules, reason="mutmut's trampoline changes the call stack"
)
def test_gradient_descent_warning_points_at_the_line_that_called_fit() -> None:
    call_line = sys._getframe().f_lineno + 2  # the _fit_like_an_estimator() line
    with pytest.warns(ConvergenceWarning) as record:
        _fit_like_an_estimator()

    # stacklevel=3 skips gradient_descent and "fit", landing on the user's line
    assert record[0].filename == __file__
    assert record[0].lineno == call_line


# --- check_gradient_descent_params ------------------------------------------


@pytest.mark.parametrize(
    ("params", "message"),
    [
        (
            {"learning_rate": 0.0, "max_iter": 1, "tol": 0.0},
            "learning_rate must be finite and > 0, got 0.0.",
        ),
        (
            {"learning_rate": 0.1, "max_iter": 0, "tol": 0.0},
            "max_iter must be >= 1, got 0.",
        ),
        (
            {"learning_rate": 0.1, "max_iter": 1, "tol": -1.0},
            "tol must be finite and >= 0, got -1.0.",
        ),
        (
            {"learning_rate": np.nan, "max_iter": 1, "tol": 0.0},
            "learning_rate must be finite and > 0, got nan.",
        ),
        (
            {"learning_rate": np.inf, "max_iter": 1, "tol": 0.0},
            "learning_rate must be finite and > 0, got inf.",
        ),
        (
            {"learning_rate": 0.1, "max_iter": 1, "tol": np.nan},
            "tol must be finite and >= 0, got nan.",
        ),
    ],
    ids=[
        "learning-rate",
        "max-iter",
        "tol",
        "learning-rate-nan",
        "learning-rate-inf",
        "tol-nan",
    ],
)
def test_check_gradient_descent_params_with_invalid_value_raises_value_error(
    params: dict[str, float], message: str
) -> None:
    with pytest.raises(ValueError, match=_exactly(message)):
        check_gradient_descent_params(**params)  # type: ignore[arg-type]


def test_check_gradient_descent_params_accepts_the_boundaries() -> None:
    # smallest valid max_iter and tol; any positive learning rate
    check_gradient_descent_params(learning_rate=1e-12, max_iter=1, tol=0.0)


# --- lbfgs: known answers ---------------------------------------------------


def _loss_towards_three(theta: FloatArray) -> tuple[float, FloatArray]:
    # the same L(theta) = 1/2 * (theta - 3)^2 as above, with its value
    return float(0.5 * np.sum((theta - 3.0) ** 2)), theta - 3.0


def test_lbfgs_on_a_quadratic_reaches_the_minimum_in_two_iterations() -> None:
    params, n_iter = lbfgs(_loss_towards_three, np.zeros(1), max_iter=10, tol=1e-6)

    # Iteration 1 has no curvature yet: the step along -grad = 3 is scaled to
    # length 1, so theta = 1. That pair (s = 1, y = grad(1) - grad(0) = 1)
    # gives the exact inverse Hessian 1, so iteration 2 is a Newton step to 3.
    np.testing.assert_allclose(params, [3.0])
    assert n_iter == 2


def test_lbfgs_first_step_moves_the_parameters_by_one() -> None:
    with pytest.warns(ConvergenceWarning):
        params, n_iter = lbfgs(_loss_towards_three, np.zeros(1), max_iter=1, tol=1e-6)

    # gradient -3 at 0; the first step has length 1, along +1
    np.testing.assert_allclose(params, [1.0])
    assert n_iter == 1


def test_lbfgs_starting_at_the_minimum_makes_no_iteration() -> None:
    params, n_iter = lbfgs(_loss_towards_three, np.array([3.0]), max_iter=10, tol=1e-6)

    np.testing.assert_allclose(params, [3.0])
    assert n_iter == 0


def test_lbfgs_with_gradient_norm_equal_to_tol_keeps_going() -> None:
    params, n_iter = lbfgs(_loss_towards_three, np.zeros(1), max_iter=10, tol=3.0)

    # gradient norm at 0 is exactly 3 == tol, so one step is taken (to 1,
    # where the norm is 2 < 3)
    np.testing.assert_allclose(params, [1.0])
    assert n_iter == 1


def test_lbfgs_with_zero_tol_stops_at_an_exactly_zero_gradient() -> None:
    # Every number on the way (0, 1, 3) is exact in floating point, so the
    # gradient reaches exactly 0. A strict "< 0" alone would never stop and
    # would warn at max_iter (filterwarnings = ["error"] fails the test).
    params, n_iter = lbfgs(_loss_towards_three, np.zeros(1), max_iter=10, tol=0.0)

    np.testing.assert_array_equal(params, [3.0])
    assert n_iter == 2


def test_lbfgs_does_not_modify_initial() -> None:
    initial = np.array([3.0])

    params, _ = lbfgs(_loss_towards_three, initial, max_iter=10, tol=1e-6)
    params[0] = 99.0

    # returned at once (no iteration), yet it must still be a separate array
    np.testing.assert_array_equal(initial, [3.0])


def _loss_near_a_log_barrier(theta: FloatArray) -> tuple[float, FloatArray]:
    # L(theta) = -2 theta - 0.1 log(1 - theta): almost linear, then a wall at
    # theta = 1 where the loss is +inf. L'(theta) = -2 + 0.1 / (1 - theta) is
    # 0 at theta = 0.95.
    loss = np.sum(-2.0 * theta - 0.1 * np.log(1.0 - theta))
    return float(loss), -2.0 + 0.1 / (1.0 - theta)


def test_lbfgs_narrows_the_step_from_both_ends_near_an_infinite_wall() -> None:
    # The first step reaches theta = 1, where the loss is inf, and the
    # nearly linear stretch before the wall makes the line search narrow
    # the bracket from both ends before it accepts a step.
    params, _ = lbfgs(_loss_near_a_log_barrier, np.zeros(1), max_iter=100, tol=1e-10)

    np.testing.assert_allclose(params, [0.95])


def _loss_with_log_barrier(theta: FloatArray) -> tuple[float, FloatArray]:
    # L(theta) = theta - log(theta): minimum at theta = 1, NaN for theta < 0
    return float(np.sum(theta - np.log(theta))), 1.0 - 1.0 / theta


def test_lbfgs_backtracks_from_an_overshoot_where_the_loss_is_nan() -> None:
    # From 3 the secant step overshoots into theta < 0, where the loss is NaN;
    # the line search must shrink the step past the minimum instead.
    params, _ = lbfgs(_loss_with_log_barrier, np.array([3.0]), max_iter=100, tol=1e-10)

    np.testing.assert_allclose(params, [1.0])


def _saddle(theta: FloatArray) -> tuple[float, FloatArray]:
    # L(theta) = theta_0^2 / 2 + K (1 - theta_0) theta_1 with K = 1e8. From
    # (1, 0) the first step goes to (0, 0), where the gradient (0, K) has
    # grown almost entirely across the step: s = (-1, 0), y = (-1, K), so
    # s.y = 1 is negligible next to y.y = 1 + K^2.
    k = 1e8
    loss = 0.5 * theta[0] ** 2 + k * (1.0 - theta[0]) * theta[1]
    gradient = np.array([theta[0] - k * theta[1], k * (1.0 - theta[0])])
    return float(loss), gradient


def test_lbfgs_drops_a_step_without_usable_curvature() -> None:
    # The pair is not stored, so the next direction is steepest descent,
    # (0, -K), along which the loss falls linearly without end: the line
    # search fails and reports the gradient norm K = 1e8.
    message = (
        "L-BFGS stopped early: the line search found no step that lowers the "
        "loss enough (gradient norm 1e+08). The loss is usually flat to machine "
        "precision here; use a larger tol or scale the features."
    )
    with pytest.warns(ConvergenceWarning, match=_exactly(message)):
        params, n_iter = lbfgs(_saddle, np.array([1.0, 0.0]), max_iter=10, tol=1e-6)

    np.testing.assert_array_equal(params, [0.0, 0.0])
    assert n_iter == 1


def _quartic(theta: FloatArray) -> tuple[float, FloatArray]:
    # L(theta) = theta^4 / 4, gradient theta^3
    return float(np.sum(theta**4) / 4.0), theta**3


def test_lbfgs_first_step_has_length_one_when_the_gradient_is_small() -> None:
    # gradient 0.5^3 = 0.125 at 0.5: a first step of length 1 (not 1 / 0.125)
    # reaches 0.375, which satisfies both Wolfe conditions
    with pytest.warns(ConvergenceWarning):
        params, _ = lbfgs(_quartic, np.array([0.5]), max_iter=1, tol=1e-6)

    np.testing.assert_allclose(params, [0.375])


def test_lbfgs_takes_the_secant_step_once_it_has_curvature() -> None:
    # From 2 (gradient 8) the first step has length 1, to theta = 1 (gradient
    # 1). The pair s = -1, y = 1 - 8 = -7 gives the inverse Hessian 1/7, so the
    # second step tries -1/7 at unit length: theta = 6/7, which satisfies both
    # Wolfe conditions and is accepted.
    with pytest.warns(ConvergenceWarning):
        params, n_iter = lbfgs(_quartic, np.array([2.0]), max_iter=2, tol=1e-6)

    np.testing.assert_allclose(params, [6.0 / 7.0])
    assert n_iter == 2


def _loss_with_overflow(theta: FloatArray) -> tuple[float, FloatArray]:
    # L(theta) = exp(theta) - theta: minimum at 0, overflows above about 709
    return float(np.sum(np.exp(theta) - theta)), np.exp(theta) - 1.0


def test_lbfgs_rejects_trial_steps_whose_loss_overflows() -> None:
    # From -3000 the slope is almost exactly -1, so the line search keeps
    # doubling the step until theta passes 709 and exp overflows to inf. NumPy
    # warns about that overflow, which filterwarnings = ["error"] would turn
    # into a failure if lbfgs did not silence it.
    params, _ = lbfgs(_loss_with_overflow, np.array([-3000.0]), max_iter=100, tol=1e-8)

    np.testing.assert_allclose(params, [0.0], atol=1e-8)


# --- lbfgs: reference --------------------------------------------------------


def _rosenbrock(theta: FloatArray) -> tuple[float, FloatArray]:
    return float(rosen(theta)), rosen_der(theta)


def test_lbfgs_finds_the_minimum_of_the_rosenbrock_function() -> None:
    params, _ = lbfgs(_rosenbrock, np.array([-1.2, 1.0]), max_iter=200, tol=1e-10)

    # the minimum of the Rosenbrock function is (1, 1); its curved valley is
    # the classic test that a plain gradient method crawls through
    np.testing.assert_allclose(params, [1.0, 1.0], rtol=1e-7)


def test_lbfgs_matches_scipy_on_a_regularized_logistic_loss() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 4))
    y = (X @ rng.normal(size=4) + rng.normal(size=100) > 0).astype(float)

    def loss_and_gradient(w: FloatArray) -> tuple[float, FloatArray]:
        z = X @ w
        proba = 0.5 * (1.0 + np.tanh(0.5 * z))  # sigmoid without overflow
        loss = np.mean(np.logaddexp(0.0, z) - y * z) + 0.005 * w @ w
        return float(loss), X.T @ (proba - y) / len(y) + 0.01 * w

    params, _ = lbfgs(loss_and_gradient, np.zeros(4), max_iter=500, tol=1e-10)
    expected = minimize(
        lambda w: loss_and_gradient(w)[0],
        np.zeros(4),
        jac=lambda w: loss_and_gradient(w)[1],
        method="L-BFGS-B",
        options={"gtol": 1e-12, "ftol": 1e-15},
    ).x

    # Both stop at a small gradient, not at the exact minimum; the loss is
    # strongly convex (L2 term) and well conditioned, so the two minimizers
    # agree to about the size of that gradient.
    np.testing.assert_allclose(params, expected, rtol=1e-8)


# --- lbfgs: failure modes ----------------------------------------------------


def test_lbfgs_without_enough_iterations_warns() -> None:
    message = (
        "L-BFGS did not converge within max_iter=1 iterations. "
        "Increase max_iter or scale the features."
    )
    with pytest.warns(ConvergenceWarning, match=_exactly(message)):
        lbfgs(_loss_towards_three, np.zeros(1), max_iter=1, tol=1e-6)


def _loss_flat_but_gradient_says_downhill(
    theta: FloatArray,
) -> tuple[float, FloatArray]:
    # a wrong gradient: the loss never changes, so no step can lower it
    return 0.0, np.ones_like(theta)


def _loss_unbounded_below(theta: FloatArray) -> tuple[float, FloatArray]:
    # L(theta) = -theta keeps decreasing, so the step grows without end
    return float(-np.sum(theta)), -np.ones_like(theta)


@pytest.mark.parametrize(
    "loss_and_gradient",
    [_loss_flat_but_gradient_says_downhill, _loss_unbounded_below],
    ids=["no-step-lowers-the-loss", "no-step-flattens-the-slope"],
)
def test_lbfgs_when_the_line_search_fails_warns_and_returns_the_last_step(
    loss_and_gradient: Callable[[FloatArray], tuple[float, FloatArray]],
) -> None:
    message = (
        "L-BFGS stopped early: the line search found no step that lowers the "
        "loss enough (gradient norm 1). The loss is usually flat to machine "
        "precision here; use a larger tol or scale the features."
    )
    with pytest.warns(ConvergenceWarning, match=_exactly(message)):
        params, n_iter = lbfgs(loss_and_gradient, np.zeros(1), max_iter=10, tol=1e-6)

    # no step was accepted, so the parameters are where they started
    np.testing.assert_array_equal(params, [0.0])
    assert n_iter == 0


@pytest.mark.parametrize(
    ("loss", "gradient"),
    [(np.inf, np.zeros(1)), (0.0, np.array([np.nan]))],
    ids=["loss", "gradient"],
)
def test_lbfgs_with_non_finite_start_raises_value_error(
    loss: float, gradient: FloatArray
) -> None:
    message = "The loss or its gradient is not finite at the initial parameters."
    with pytest.raises(ValueError, match=_exactly(message)):
        lbfgs(lambda theta: (loss, gradient), np.zeros(1), max_iter=10, tol=1e-6)


def _fit_with_lbfgs_out_of_iterations() -> None:
    """Stand-in for an estimator's ``fit``, which calls the helper directly."""
    lbfgs(_loss_towards_three, np.zeros(1), max_iter=1, tol=1e-6)


def _fit_with_lbfgs_on_a_flat_loss() -> None:
    lbfgs(_loss_flat_but_gradient_says_downhill, np.zeros(1), max_iter=1, tol=1e-6)


@pytest.mark.skipif(
    "mutmut" in sys.modules, reason="mutmut's trampoline changes the call stack"
)
@pytest.mark.parametrize(
    "fit",
    [_fit_with_lbfgs_out_of_iterations, _fit_with_lbfgs_on_a_flat_loss],
    ids=["max-iter", "line-search"],
)
def test_lbfgs_warning_points_at_the_line_that_called_fit(
    fit: Callable[[], None],
) -> None:
    call_line = sys._getframe().f_lineno + 2  # the fit() line
    with pytest.warns(ConvergenceWarning) as record:
        fit()

    # stacklevel=3 skips lbfgs and "fit", landing on the user's line
    assert record[0].filename == __file__
    assert record[0].lineno == call_line


# --- lbfgs: line search -----------------------------------------------------
# Private helpers, tested directly because L-BFGS reaches the same minimum
# with many step rules; only these tests pin down the rules themselves. The
# loss along the search line is L(alpha) = 1/2 (alpha - 3)^2 from alpha = 0:
# loss 4.5, slope -3. Strong Wolfe (c1 = 1e-4, c2 = 0.9) accepts alpha when
# L(alpha) <= 4.5 - 3e-4 alpha, i.e. alpha <= 5.9994, and |alpha - 3| <= 2.7,
# i.e. 0.3 <= alpha <= 5.7.


def _search_from_zero(first: float) -> float:
    point = _line_search(
        _loss_towards_three, np.zeros(1), 4.5, np.array([-3.0]), np.ones(1), first
    )
    assert point is not None
    return point[0]


def test_line_search_accepts_a_first_step_that_meets_both_conditions() -> None:
    # alpha = 5 overshoots the minimum but is in [0.3, 5.7]
    assert _search_from_zero(5.0) == 5.0


def test_line_search_doubles_a_step_that_is_too_short() -> None:
    # 0.1 and 0.2 are below 0.3; doubling again gives 0.4
    assert _search_from_zero(0.1) == 0.4


def test_line_search_narrows_a_step_that_is_too_long() -> None:
    # alpha = 8 fails sufficient decrease; the quadratic through the bracket
    # [0, 8] is the loss itself, so interpolation lands on its minimum, 3
    assert _search_from_zero(8.0) == pytest.approx(3.0, rel=1e-12)


def _cubic(theta: FloatArray) -> tuple[float, FloatArray]:
    # L(theta) = -theta (theta - 2)^2: slope -4 at 0, back to 0 at theta = 2,
    # L'(theta) = -(theta - 2)(3 theta - 2), so L(1) = -1 and L'(1) = 1
    loss = -np.sum(theta * (theta - 2.0) ** 2)
    return float(loss), -(theta - 2.0) * (3.0 * theta - 2.0)


def test_line_search_rejects_a_step_that_does_not_lower_the_loss_enough() -> None:
    # alpha = 2 has |slope| 0 but L(2) = 0 = L(0): not the decrease that
    # c1 asks for (L <= -4e-4 alpha). The quadratic through (0, 0, -4) and
    # (2, 0) has its minimum at 1, where L = -1 and |L'| = 1 <= 0.9 * 4.
    point = _line_search(
        _cubic, np.zeros(1), 0.0, np.array([-4.0]), np.ones(1), first=2.0
    )

    assert point is not None
    assert point[0] == pytest.approx(1.0, rel=1e-12)


@pytest.mark.parametrize(
    ("low", "high", "expected"),
    [
        # (alpha - 0.3)^2 through (0, 0.09, -0.6) and (1, 0.49): minimum 0.3
        ((0.0, 0.09, -0.6), (1.0, 0.49, 0.8), 0.3),
        # (alpha - 0.8)^2 with the bracket the other way round: minimum 0.8
        ((1.0, 0.04, 0.4), (0.0, 0.64, -1.6), 0.8),
        # (alpha - 2)^2 has its minimum outside [0, 1]: kept at 90%
        ((0.0, 4.0, -4.0), (1.0, 1.0, -2.0), 0.9),
        # (alpha - 0.05)^2 on [0, 2]: the minimum is too close to low, kept
        # at 10% of the width
        ((0.0, 0.0025, -0.1), (2.0, 3.8025, 3.9), 0.2),
        # a straight line -alpha has no minimum: bisect
        ((0.0, 0.0, -1.0), (1.0, -1.0, -1.0), 0.5),
        # a non-finite loss at high: bisect
        ((0.0, 1.0, -1.0), (1.0, np.inf, np.nan), 0.5),
    ],
    ids=["inside", "reversed", "clip-high", "clip-low", "linear", "non-finite"],
)
def test_interpolate_returns_the_clipped_minimum_of_the_quadratic(
    low: tuple[float, float, float],
    high: tuple[float, float, float],
    expected: float,
) -> None:
    assert _interpolate(low, high) == pytest.approx(expected, rel=1e-12)


# --- check_lbfgs_params ------------------------------------------------------


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"max_iter": 0, "tol": 0.0}, "max_iter must be >= 1, got 0."),
        ({"max_iter": 1, "tol": -1.0}, "tol must be finite and >= 0, got -1.0."),
        ({"max_iter": 1, "tol": np.nan}, "tol must be finite and >= 0, got nan."),
    ],
    ids=["max-iter", "tol", "tol-nan"],
)
def test_check_lbfgs_params_with_invalid_value_raises_value_error(
    params: dict[str, float], message: str
) -> None:
    with pytest.raises(ValueError, match=_exactly(message)):
        check_lbfgs_params(**params)  # type: ignore[arg-type]


def test_check_lbfgs_params_accepts_the_boundaries() -> None:
    check_lbfgs_params(max_iter=1, tol=0.0)


# --- sgd: known answers -----------------------------------------------------
# Unless a test says otherwise, every sample has the loss used above,
# 1/2 * (theta - 3)^2, so every batch has the gradient theta - 3.


def _half_squared_distance_to_three(theta: FloatArray) -> float:
    return float(0.5 * np.sum((theta - 3.0) ** 2))


def _batch_gradient_towards_three(
    theta: FloatArray, batch: NDArray[np.intp]
) -> FloatArray:
    return theta - 3.0


def _sgd(**overrides: object) -> tuple[FloatArray, int]:
    """Run sgd on the loss towards three, with small defaults to override."""
    arguments: dict[str, object] = {
        "loss": _half_squared_distance_to_three,
        "gradient": _batch_gradient_towards_three,
        "initial": np.zeros(1),
        "n_samples": 4,
        "learning_rate": 0.5,
        "batch_size": 4,
        "max_iter": 100,
        "tol": 1e-6,
        "n_iter_no_change": 2,
        "rng": np.random.default_rng(0),
    }
    arguments.update(overrides)
    return sgd(**arguments)  # type: ignore[arg-type]


@pytest.mark.parametrize("batch_size", [4, 100], ids=["all-samples", "more"])
def test_sgd_with_one_batch_per_epoch_is_gradient_descent(batch_size: int) -> None:
    with pytest.warns(ConvergenceWarning):
        params, n_iter = _sgd(batch_size=batch_size, max_iter=2)

    # One update per epoch, as in gradient descent with learning_rate 0.5:
    # theta_1 = 0 - 0.5 * (0 - 3) = 1.5; theta_2 = 1.5 - 0.5 * (1.5 - 3) = 2.25
    np.testing.assert_allclose(params, [2.25])
    assert n_iter == 2


def test_sgd_makes_one_update_per_batch() -> None:
    with pytest.warns(ConvergenceWarning):
        params, _ = _sgd(batch_size=2, max_iter=1)

    # Four samples in batches of 2: two updates in the epoch, each halving
    # the distance to 3: 0 -> 1.5 -> 2.25
    np.testing.assert_allclose(params, [2.25])


def test_sgd_splits_each_shuffled_epoch_into_consecutive_batches() -> None:
    batches: list[NDArray[np.intp]] = []

    def record(theta: FloatArray, batch: NDArray[np.intp]) -> FloatArray:
        batches.append(batch)
        return np.zeros_like(theta)

    with pytest.warns(ConvergenceWarning):
        _sgd(
            gradient=record, n_samples=5, batch_size=2, max_iter=1, n_iter_no_change=100
        )

    # 5 samples in batches of 2 give sizes 2, 2, 1, covering each sample once
    assert [len(batch) for batch in batches] == [2, 2, 1]
    assert sorted(np.concatenate(batches).tolist()) == [0, 1, 2, 3, 4]


def test_sgd_shuffles_the_samples_again_every_epoch() -> None:
    batches: list[NDArray[np.intp]] = []

    def record(theta: FloatArray, batch: NDArray[np.intp]) -> FloatArray:
        batches.append(batch)
        return np.zeros_like(theta)

    with pytest.warns(ConvergenceWarning):
        _sgd(
            gradient=record, n_samples=8, batch_size=8, max_iter=2, n_iter_no_change=100
        )

    # each epoch is one batch holding all 8 samples, in a new random order
    assert sorted(batches[0].tolist()) == sorted(batches[1].tolist())
    assert batches[0].tolist() != batches[1].tolist()


def test_sgd_with_the_same_generator_seed_is_reproducible() -> None:
    batches: list[list[int]] = []

    def record(theta: FloatArray, batch: NDArray[np.intp]) -> FloatArray:
        batches.append(batch.tolist())
        return np.zeros_like(theta)

    with pytest.warns(ConvergenceWarning):
        _sgd(
            gradient=record, n_samples=8, batch_size=8, max_iter=1, n_iter_no_change=100
        )
    with pytest.warns(ConvergenceWarning):
        _sgd(
            gradient=record, n_samples=8, batch_size=8, max_iter=1, n_iter_no_change=100
        )

    assert batches[0] == batches[1]


def test_sgd_batch_gradient_sees_only_its_own_samples() -> None:
    # Sample i pulls theta to targets[i]. With step 1 and one sample per
    # batch, each update jumps to that sample's target, so after one epoch
    # theta is the target of whichever sample came last: 0 or 4, never 2.
    targets = np.array([0.0, 4.0])

    def gradient(theta: FloatArray, batch: NDArray[np.intp]) -> FloatArray:
        return theta - float(targets[batch].mean())

    with pytest.warns(ConvergenceWarning):
        params, _ = _sgd(
            gradient=gradient, n_samples=2, learning_rate=1.0, batch_size=1, max_iter=1
        )

    assert params[0] in (0.0, 4.0)


def test_sgd_does_not_modify_initial() -> None:
    initial = np.array([3.0])

    params, _ = _sgd(initial=initial)
    params[0] = 99.0

    np.testing.assert_array_equal(initial, [3.0])


# --- sgd: stopping rule -----------------------------------------------------


def _scripted_losses(values: list[float]) -> Callable[[FloatArray], float]:
    """A loss that returns the given values, one per epoch, in order.

    sgd first reads the loss at the start; 10 is above every scripted value,
    so the warning about a loss that rose never applies.
    """
    remaining = iter([10.0, *values])
    return lambda theta: next(remaining)


def _no_gradient(theta: FloatArray, batch: NDArray[np.intp]) -> FloatArray:
    return np.zeros_like(theta)


@pytest.mark.parametrize(
    ("losses", "expected_epochs"),
    [
        # A drop of exactly tol = 0.5 (4 -> 3.5) still counts as an
        # improvement; then two epochs at 3.5 do not improve: stop after 5.
        ([5.0, 4.0, 3.5, 3.5, 3.5, 3.5], 5),
        # An improvement (5 -> 4) resets the count: 5, 5 (one), 4 (reset),
        # 4 (one), 4 (two): stop after 5, not 4.
        ([5.0, 5.0, 4.0, 4.0, 4.0, 4.0], 5),
        # A worse epoch does not become the best: after 5, 6 (one), 4.8 is
        # not 0.5 below 5 (two): stop after 3.
        ([5.0, 6.0, 4.8, 4.0, 3.0, 2.0], 3),
    ],
    ids=["drop-equal-to-tol", "improvement-resets", "best-is-the-minimum"],
)
def test_sgd_stops_after_n_iter_no_change_epochs_without_improvement(
    losses: list[float], expected_epochs: int
) -> None:
    _, n_iter = _sgd(
        loss=_scripted_losses(losses),
        gradient=_no_gradient,
        tol=0.5,
        n_iter_no_change=2,
    )

    assert n_iter == expected_epochs


def test_sgd_starting_at_the_minimum_stops_after_n_iter_no_change_more_epochs() -> None:
    # the loss is 0 every epoch: the first sets the best, the next 3 do not
    # improve on it
    params, n_iter = _sgd(initial=np.array([3.0]), n_iter_no_change=3)

    np.testing.assert_allclose(params, [3.0])
    assert n_iter == 4


# --- sgd: reference ---------------------------------------------------------


def _least_squares(
    noise: float,
) -> tuple[
    Callable[[FloatArray], float],
    Callable[[FloatArray, NDArray[np.intp]], FloatArray],
    FloatArray,
]:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    y = X @ np.array([1.0, -2.0, 0.5]) + noise * rng.normal(size=200)

    def loss(w: FloatArray) -> float:
        residuals = X @ w - y
        return float(residuals @ residuals) / (2 * len(y))

    def gradient(w: FloatArray, batch: NDArray[np.intp]) -> FloatArray:
        X_batch = X[batch]
        result: FloatArray = X_batch.T @ (X_batch @ w - y[batch]) / len(batch)
        return result

    exact: FloatArray = np.linalg.lstsq(X, y, rcond=None)[0]
    return loss, gradient, exact


def test_sgd_on_noiseless_least_squares_reaches_the_exact_weights() -> None:
    loss, gradient, exact = _least_squares(noise=0.0)

    params, _ = _sgd(
        loss=loss,
        gradient=gradient,
        initial=np.zeros(3),
        n_samples=200,
        learning_rate=0.1,
        batch_size=10,
        tol=1e-12,
    )

    # Every sample is fitted exactly at the minimum, so every batch gradient
    # vanishes there and a constant step converges to it.
    np.testing.assert_allclose(params, exact, rtol=0, atol=1e-6)


def test_sgd_on_noisy_least_squares_settles_near_the_exact_weights() -> None:
    loss, gradient, exact = _least_squares(noise=0.5)

    params, _ = _sgd(
        loss=loss,
        gradient=gradient,
        initial=np.zeros(3),
        n_samples=200,
        learning_rate=0.01,
        batch_size=10,
        tol=1e-8,
        n_iter_no_change=5,
    )

    # With noise the batch gradients do not vanish at the minimum, so a
    # constant step keeps the weights moving around it, by an amount that
    # grows with the step: about 1e-3 here.
    np.testing.assert_allclose(params, exact, rtol=0, atol=1e-2)


# --- sgd: failure modes -----------------------------------------------------


def test_sgd_without_enough_epochs_warns() -> None:
    message = (
        "SGD did not converge within max_iter=2 epochs. Increase max_iter, or "
        "lower learning_rate or tol, or scale the features."
    )
    with pytest.warns(ConvergenceWarning, match=_exactly(message)):
        _sgd(max_iter=2)


@pytest.mark.parametrize(
    "overrides",
    [
        # theta - 3 doubles and flips sign every update, so it overflows after
        # about 1000 updates. One epoch of 2000 single-sample updates goes on
        # past that, to inf - inf = NaN, which must not leak NumPy's
        # invalid-value warning before the end-of-epoch check raises.
        {"learning_rate": 3.0, "batch_size": 1, "n_samples": 2000},
        # the weights stay finite but the loss is not
        {"loss": lambda theta: np.nan},
    ],
    ids=["weights", "loss"],
)
def test_sgd_that_diverges_raises_value_error(overrides: dict[str, object]) -> None:
    message = (
        "SGD diverged: the weights or the loss are not finite. "
        "Use a smaller learning_rate or scale the features."
    )
    with pytest.raises(ValueError, match=_exactly(message)):
        _sgd(**overrides)


def test_sgd_that_stops_with_a_higher_loss_than_at_the_start_warns() -> None:
    # Step 2.5 multiplies theta - 3 by 1 - 2.5 = -1.5 each epoch (one batch):
    # the loss rises from 4.5, so epochs 2 and 3 do not improve and fitting
    # stops, at theta = 3 - 3 * (-1.5)^3 = 13.125, worse than where it began.
    message = (
        "SGD stopped with a higher loss than it started with, so it did not "
        "converge. Use a smaller learning_rate or scale the features."
    )
    with pytest.warns(ConvergenceWarning, match=_exactly(message)):
        params, n_iter = _sgd(learning_rate=2.5)

    np.testing.assert_allclose(params, [13.125])
    assert n_iter == 3


def _fit_with_sgd_out_of_epochs() -> None:
    """Stand-in for an estimator's ``fit``, which calls the helper directly."""
    sgd(
        _half_squared_distance_to_three,
        _batch_gradient_towards_three,
        np.zeros(1),
        4,
        learning_rate=0.5,
        batch_size=4,
        max_iter=1,
        tol=1e-6,
        n_iter_no_change=2,
        rng=np.random.default_rng(0),
    )


def _fit_with_sgd_too_large_a_step() -> None:
    sgd(
        _half_squared_distance_to_three,
        _batch_gradient_towards_three,
        np.zeros(1),
        4,
        learning_rate=2.5,
        batch_size=4,
        max_iter=100,
        tol=1e-6,
        n_iter_no_change=2,
        rng=np.random.default_rng(0),
    )


@pytest.mark.skipif(
    "mutmut" in sys.modules, reason="mutmut's trampoline changes the call stack"
)
@pytest.mark.parametrize(
    "fit",
    [_fit_with_sgd_out_of_epochs, _fit_with_sgd_too_large_a_step],
    ids=["max-iter", "loss-rose"],
)
def test_sgd_warning_points_at_the_line_that_called_fit(
    fit: Callable[[], None],
) -> None:
    call_line = sys._getframe().f_lineno + 2  # the fit() line
    with pytest.warns(ConvergenceWarning) as record:
        fit()

    # stacklevel=3 skips sgd and "fit", landing on the user's line
    assert record[0].filename == __file__
    assert record[0].lineno == call_line


# --- check_sgd_params --------------------------------------------------------

_VALID_SGD_PARAMS = {
    "learning_rate": 0.1,
    "batch_size": 1,
    "max_iter": 1,
    "tol": 0.0,
    "n_iter_no_change": 1,
}


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("learning_rate", 0.0, "learning_rate must be finite and > 0, got 0.0."),
        ("batch_size", 0, "batch_size must be >= 1, got 0."),
        ("max_iter", 0, "max_iter must be >= 1, got 0."),
        ("tol", -1.0, "tol must be finite and >= 0, got -1.0."),
        ("tol", np.nan, "tol must be finite and >= 0, got nan."),
        ("n_iter_no_change", 0, "n_iter_no_change must be >= 1, got 0."),
    ],
    ids=[
        "learning-rate",
        "batch-size",
        "max-iter",
        "tol",
        "tol-nan",
        "n-iter-no-change",
    ],
)
def test_check_sgd_params_with_invalid_value_raises_value_error(
    name: str, value: float, message: str
) -> None:
    params = {**_VALID_SGD_PARAMS, name: value}

    with pytest.raises(ValueError, match=_exactly(message)):
        check_sgd_params(**params)  # type: ignore[arg-type]


def test_check_sgd_params_accepts_the_boundaries() -> None:
    # smallest valid batch, epochs, patience and tol; any positive step
    check_sgd_params(**_VALID_SGD_PARAMS)  # type: ignore[arg-type]
