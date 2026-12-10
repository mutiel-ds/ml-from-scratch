"""Logistic regression: probabilities, regularization, feature scaling.

Run with ``uv run python examples/logistic_regression.py``.

1. Classify two noisy clusters, with string labels, and read probabilities.
2. Classify three clusters (softmax regression): one row of weights per class.
3. How the penalty ``alpha`` shrinks the weights and softens the probabilities.
4. Why features should be scaled: gradient descent needs far more iterations
   (or fails to converge) on features of very different magnitudes, while
   L-BFGS (the default solver) copes much better.
5. Linearly separable data: without a penalty the weights grow without bound.
6. The three solvers against scikit-learn's ``LogisticRegression``, when it is
   installed. SGD with a constant step only gets close to the minimum.
7. A benchmark times ``fit`` with every solver, and scikit-learn's when it is
   installed, on binary problems of growing size.
"""

import time
import warnings
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from mlfs.exceptions import ConvergenceWarning
from mlfs.linear_model import LogisticRegression


def make_clusters(
    n_samples: int = 200,
) -> tuple[NDArray[np.float64], NDArray[np.str_]]:
    """Two overlapping Gaussian clusters labelled "cat" and "dog"."""
    rng = np.random.default_rng(0)
    is_dog = rng.random(n_samples) < 0.5
    centers = np.where(is_dog[:, None], [1.0, 1.0], [-1.0, -1.0])
    X = centers + rng.normal(size=(n_samples, 2))
    y = np.where(is_dog, "dog", "cat")
    return X, y


def make_three_clusters(
    n_samples: int = 300,
) -> tuple[NDArray[np.float64], NDArray[np.str_]]:
    """Three overlapping Gaussian clusters labelled "cat", "dog" and "fox"."""
    rng = np.random.default_rng(2)
    kind = rng.integers(0, 3, size=n_samples)
    centers = np.array([[-2.0, 0.0], [2.0, 0.0], [0.0, 2.5]])
    X = centers[kind] + rng.normal(size=(n_samples, 2))
    y = np.array(["cat", "dog", "fox"])[kind]
    return X, y


def standardize(X: NDArray[np.float64]) -> NDArray[np.float64]:
    """Give every feature mean 0 and standard deviation 1."""
    result: NDArray[np.float64] = (X - X.mean(axis=0)) / X.std(axis=0)
    return result


def show_classification() -> None:
    """Fit on string labels and print accuracy and a few probabilities."""
    X, y = make_clusters()
    model = LogisticRegression().fit(X, y)

    print("Classification (labels are strings)")
    print(f"  classes_ = {model.classes_}  (the second one is the positive class)")
    print(f"  accuracy = {model.score(X, y):.3f}")
    for point in ([-2.0, -2.0], [0.0, 0.0], [2.0, 2.0]):
        proba = model.predict_proba([point])[0]
        label = model.predict([point])[0]
        print(
            f"  x = {point}: P(cat) = {proba[0]:.3f}, P(dog) = {proba[1]:.3f}"
            f" -> {label}"
        )


def show_multiclass() -> None:
    """With three classes each one gets its own weights and intercept."""
    X, y = make_three_clusters()
    model = LogisticRegression().fit(X, y)

    print("\nThree classes (softmax regression)")
    print(f"  classes_ = {model.classes_}")
    print(f"  coef_ has shape {model.coef_.shape}: one row per class")
    print(f"  its rows sum to zero: {np.abs(model.coef_.sum(axis=0)).max():.1e}")
    print(f"  accuracy = {model.score(X, y):.3f}")
    for point in ([-2.0, 0.0], [0.0, 0.8], [0.0, 3.0]):
        proba = model.predict_proba([point])[0]
        shown = ", ".join(
            f"P({name}) = {p:.3f}"
            for name, p in zip(model.classes_, proba, strict=True)
        )
        print(f"  x = {point}: {shown} -> {model.predict([point])[0]}")


def show_regularization() -> None:
    """Print how the weight norm falls as alpha grows."""
    X, y = make_clusters()

    print("\nRegularization (the intercept is never penalized)")
    for alpha in [0.0, 1.0, 10.0, 100.0]:
        model = LogisticRegression(alpha=alpha).fit(X, y)
        confident = np.mean(np.max(model.predict_proba(X), axis=1) > 0.9)
        print(
            f"  alpha={alpha:>6}: ||w|| = {np.linalg.norm(model.coef_):.3f}, "
            f"{confident:.0%} of the predictions have probability > 0.9"
        )


def fit_and_count(X: NDArray[np.float64], y: NDArray[np.str_], solver: str) -> str:
    """Fit with a fixed budget and describe how it went."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = LogisticRegression(solver=solver, max_iter=20_000).fit(X, y)
    if any(issubclass(w.category, ConvergenceWarning) for w in caught):
        return f"did NOT converge in {model.n_iter_} iterations"
    return f"converged in {model.n_iter_} iterations"


def show_scaling() -> None:
    """Compare convergence with and without feature scaling."""
    X, y = make_clusters()
    X_unscaled = X * np.array([1.0, 100.0])  # second feature in other units

    print("\nFeature scaling (second feature multiplied by 100)")
    for solver in ["gradient_descent", "lbfgs"]:
        print(f"  {solver}")
        print(f"    raw features: {fit_and_count(X_unscaled, y, solver)}")
        print(f"    standardized: {fit_and_count(standardize(X_unscaled), y, solver)}")


def show_separable_data() -> None:
    """Without a penalty the loss has no minimum on separable data.

    The gradient still gets arbitrarily small as the weight grows, so the solver
    stops wherever ``tol`` says: a tighter ``tol`` gives a larger weight.
    """
    X = np.array([[1.0], [2.0], [-1.0], [-2.0]])
    y = np.array([1, 1, 0, 0])

    print("\nLinearly separable data")
    for alpha in [0.0, 1.0]:
        for tol in [1e-4, 1e-8]:
            model = LogisticRegression(alpha=alpha, tol=tol).fit(X, y)
            print(
                f"  alpha={alpha}, tol={tol:.0e}: w = {model.coef_[0, 0]:.3f} after "
                f"{model.n_iter_} iterations"
            )


def our_solvers(alpha: float) -> dict[str, LogisticRegression]:
    """Return one unfitted model per solver."""
    return {
        "mlfs lbfgs": LogisticRegression(alpha=alpha, tol=1e-8),
        "mlfs gradient descent": LogisticRegression(
            alpha=alpha,
            solver="gradient_descent",
            learning_rate=0.5,
            max_iter=100_000,
            tol=1e-8,
        ),
        # For SGD, tol is a loss improvement, not a gradient norm.
        "mlfs sgd": LogisticRegression(
            alpha=alpha,
            solver="sgd",
            learning_rate=0.05,
            batch_size=10,
            random_state=0,
        ),
    }


def compare_with_sklearn() -> None:
    """Compare every solver with scikit-learn, whose ``C`` is ``1 / alpha``."""
    print("\nAgreement with scikit-learn (alpha=1, i.e. C=1)")
    try:
        # scikit-learn is only a dev dependency, so this part is optional.
        from sklearn.linear_model import LogisticRegression as SklearnLogReg
    except ImportError:
        print("  (scikit-learn not installed: skipping the comparison)")
        return

    for title, (X, y) in [
        ("two classes", make_clusters()),
        ("three classes", make_three_clusters()),
    ]:
        # newton-cg reaches a tight tolerance more reliably than lbfgs.
        reference = SklearnLogReg(C=1.0, solver="newton-cg", tol=1e-10).fit(X, y)
        expected = reference.predict_proba(X)
        print(f"  {title}: largest difference between predicted probabilities")
        for name, model in our_solvers(alpha=1.0).items():
            model.fit(X, y)
            gap = np.abs(model.predict_proba(X) - expected).max()
            unit = "epochs" if model.solver == "sgd" else "iterations"
            print(f"    {name:<24}{gap:.1e}  ({model.n_iter_} {unit})")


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
    """Time ``fit`` on one random, standardized problem and print a table.

    Plain gradient descent needs many cheap steps, while L-BFGS uses curvature
    information to need only a few. SGD makes many updates per pass over the
    data, but stops at an approximate solution. scikit-learn's L-BFGS runs
    compiled code, so it can still be faster per iteration: the point of this
    library is clarity.
    """
    rng = np.random.default_rng(1)
    X = rng.normal(size=(n_samples, n_features))
    probability = 1 / (1 + np.exp(-(X @ rng.normal(size=n_features))))
    y = (rng.random(n_samples) < probability).astype(int)

    def fit_with(solver: str) -> LogisticRegression:
        # Hitting max_iter is fine for timing; keep the output clean.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            return LogisticRegression(
                solver=solver, max_iter=10_000, random_state=0
            ).fit(X, y)

    methods: dict[str, Callable[[], object]] = {
        "mlfs lbfgs": lambda: fit_with("lbfgs"),
        "mlfs gradient descent": lambda: fit_with("gradient_descent"),
        "mlfs sgd": lambda: fit_with("sgd"),
    }
    try:
        # scikit-learn is only a dev dependency, so this part is optional.
        from sklearn.linear_model import LogisticRegression as SklearnLogReg

        methods["sklearn (lbfgs)"] = lambda: SklearnLogReg(tol=1e-6).fit(X, y)
    except ImportError:
        print("(scikit-learn not installed: skipping the reference timing)")

    print(f"\nn_samples={n_samples}, n_features={n_features} (best of 5, ms)")
    for name, func in methods.items():
        print(f"  {name:<26}{best_time(func):>10.3f}")


def main() -> None:
    """Run all the demonstrations and the benchmark."""
    show_classification()
    show_multiclass()
    show_regularization()
    show_scaling()
    show_separable_data()
    compare_with_sklearn()

    for n_samples, n_features in [(100, 3), (2_000, 10), (20_000, 30)]:
        benchmark(n_samples, n_features)


if __name__ == "__main__":
    main()
