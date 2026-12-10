"""Linear regression five ways: closed form, library solvers and by hand.

Run with ``uv run python examples/linear_regression.py``.

1. ``LinearRegression(solver="lstsq")``: closed-form least squares.
2. ``LinearRegression(solver="gradient_descent")``: the library solver, which
   centers the data and learns only the weights.
3. ``LinearRegression(solver="lbfgs")``: the same loss, minimized with a
   quasi-Newton method that needs no learning rate.
4. ``LinearRegression(solver="sgd")``: mini-batch stochastic gradient descent,
   which updates the weights after every few samples.
5. A standalone loop below that learns the weights *and* the bias with their
   own gradients. It is the textbook version, kept here for learning purposes.

All but SGD recover exactly the same line. SGD with a constant step only gets
close to it on noisy data, by an amount that shrinks with the learning rate,
which a short section shows. A final section then times every method,
and compares them with scikit-learn's ``LinearRegression`` when it is installed.
"""

import time
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from mlfs.linear_model import LinearRegression


def gradient_descent_with_bias(
    X: NDArray[np.float64],
    y: NDArray[np.float64],
    learning_rate: float = 0.1,
    max_iter: int = 10_000,
    tol: float = 1e-12,
) -> tuple[NDArray[np.float64], float]:
    """Minimize ``(1 / 2n) * ||Xw + b - y||^2`` over both ``w`` and ``b``.

    With residuals ``r = Xw + b - y`` the gradients are

        dL/dw = X^T r / n        dL/db = mean(r)

    The bias gradient is just the average residual: ``b`` behaves like the
    weight of a feature that is always 1.
    """
    n_samples, n_features = X.shape
    w = np.zeros(n_features)
    b = 0.0

    for _ in range(max_iter):
        residuals = X @ w + b - y
        grad_w = X.T @ residuals / n_samples
        grad_b = residuals.mean()
        if np.sqrt(grad_w @ grad_w + grad_b**2) < tol:
            break
        w = w - learning_rate * grad_w
        b = b - learning_rate * grad_b

    return w, float(b)


def best_time(func: Callable[[], object], repeats: int = 5) -> float:
    """Return the fastest of ``repeats`` runs of ``func``, in milliseconds.

    The minimum is the least noisy estimate: other processes can only make a
    run slower, never faster.
    """
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        func()
        times.append(time.perf_counter() - start)
    return min(times) * 1e3


def benchmark(n_samples: int, n_features: int) -> None:
    """Time every method on one random problem and print a small table."""
    rng = np.random.default_rng(1)
    X = rng.normal(size=(n_samples, n_features))
    y = X @ rng.normal(size=n_features) + 1.0 + rng.normal(size=n_samples)

    gd_kwargs = {"learning_rate": 0.1, "max_iter": 10_000, "tol": 1e-8}
    methods: dict[str, Callable[[], object]] = {
        "mlfs lstsq": lambda: LinearRegression().fit(X, y),
        "mlfs gradient descent": lambda: LinearRegression(
            solver="gradient_descent", **gd_kwargs
        ).fit(X, y),
        "mlfs lbfgs": lambda: LinearRegression(solver="lbfgs", tol=1e-8).fit(X, y),
        "mlfs sgd": lambda: LinearRegression(solver="sgd", random_state=0).fit(X, y),
        "by-hand GD with bias": lambda: gradient_descent_with_bias(
            X, y, tol=gd_kwargs["tol"]
        ),
    }
    try:
        # scikit-learn is only a dev dependency, so this part is optional.
        from sklearn.linear_model import LinearRegression as SklearnLinearRegression

        methods["sklearn LinearRegression"] = lambda: SklearnLinearRegression().fit(
            X, y
        )
    except ImportError:
        print("(scikit-learn not installed: skipping the reference timing)")

    print(f"\nn_samples={n_samples}, n_features={n_features} (best of 5, ms)")
    for name, func in methods.items():
        print(f"  {name:<26}{best_time(func):>10.3f}")


def show_sgd_noise(
    X: NDArray[np.float64], y: NDArray[np.float64], exact: NDArray[np.float64]
) -> None:
    """Print how close SGD gets to the closed form for several learning rates."""
    print("\nSGD: a smaller step ends closer to the closed-form weights")
    for learning_rate in [0.1, 0.01, 0.001]:
        model = LinearRegression(
            solver="sgd",
            learning_rate=learning_rate,
            batch_size=10,
            max_iter=10_000,
            # Stop only when the loss no longer improves at all, so that a small
            # step is not cut short while it is still making slow progress.
            tol=0.0,
            random_state=0,
        ).fit(X, y)
        gap = np.abs(model.coef_ - exact).max()
        print(
            f"  learning_rate={learning_rate:<6} largest difference {gap:.1e} "
            f"after {model.n_iter_} epochs"
        )


def main() -> None:
    """Fit the same noisy data with all five methods and compare them."""
    rng = np.random.default_rng(0)
    true_w = np.array([1.5, -2.0, 0.5])
    true_b = 3.0
    X = rng.normal(size=(100, 3))
    y = X @ true_w + true_b + rng.normal(scale=0.5, size=100)

    closed_form = LinearRegression(solver="lstsq").fit(X, y)
    library_gd = LinearRegression(
        solver="gradient_descent", learning_rate=0.1, max_iter=10_000, tol=1e-12
    ).fit(X, y)
    # L-BFGS compares loss values, so it cannot reach as small a gradient norm
    # as gradient descent.
    library_lbfgs = LinearRegression(solver="lbfgs", tol=1e-9).fit(X, y)
    library_sgd = LinearRegression(solver="sgd", batch_size=10, random_state=0).fit(
        X, y
    )
    w_by_hand, b_by_hand = gradient_descent_with_bias(X, y)

    rows = {
        "true": (true_w, true_b),
        "lstsq": (closed_form.coef_, closed_form.intercept_),
        "library GD": (library_gd.coef_, library_gd.intercept_),
        "library LBFGS": (library_lbfgs.coef_, library_lbfgs.intercept_),
        "library SGD": (library_sgd.coef_, library_sgd.intercept_),
        "GD with bias": (w_by_hand, b_by_hand),
    }
    for name, (w, b) in rows.items():
        print(f"{name:<13} w = {np.round(w, 4)}  b = {b:.4f}")

    # Tolerance: the iterative solvers stop at a gradient norm of 1e-9 or less.
    agree = all(
        np.allclose(w, closed_form.coef_, rtol=0.0, atol=1e-8)
        for w in (library_gd.coef_, library_lbfgs.coef_, w_by_hand)
    )
    print(f"\nAll but SGD agree on the weights: {agree}")
    print(
        f"Iterations: gradient descent {library_gd.n_iter_}, "
        f"L-BFGS {library_lbfgs.n_iter_}, SGD {library_sgd.n_iter_} epochs"
    )
    print(f"R^2 of the closed-form fit: {closed_form.score(X, y):.4f}")
    show_sgd_noise(X, y, closed_form.coef_)

    for n_samples, n_features in [(100, 3), (10_000, 20), (100_000, 50)]:
        benchmark(n_samples, n_features)


if __name__ == "__main__":
    main()
