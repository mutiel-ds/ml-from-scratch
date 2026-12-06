"""StandardScaler: why features on different scales need standardizing.

Run with ``uv run python examples/standard_scaler.py``.

1. The statistics learned by the scaler on a tiny dataset.
2. k-nearest neighbors on a feature in metres and a feature in grams: the
   distance is dominated by the grams unless the data is standardized.
3. Gradient descent: how many steps logistic regression needs, with and
   without standardization.
4. Agreement with scikit-learn's ``StandardScaler`` when it is installed.
"""

import warnings

import numpy as np
from numpy.typing import NDArray

from mlfs.exceptions import ConvergenceWarning
from mlfs.linear_model import LogisticRegression
from mlfs.model_selection import train_test_split
from mlfs.neighbors import KNeighborsClassifier
from mlfs.preprocessing import StandardScaler


def make_data(
    n_samples: int = 400,
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Two classes told apart by a length in metres; a mass in grams is noise.

    The class means of the first feature differ by 0.2 m (about 2 standard
    deviations), while the second feature, with a spread of thousands of
    grams, carries no information at all.
    """
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=n_samples)
    length_m = 1.0 + 0.2 * y + rng.normal(scale=0.1, size=n_samples)
    mass_g = rng.normal(loc=70_000.0, scale=15_000.0, size=n_samples)
    return np.column_stack([length_m, mass_g]), y.astype(np.int64)


def show_statistics() -> None:
    """Print what the scaler learns from a tiny dataset."""
    X = [[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]]
    scaler = StandardScaler().fit(X)

    print("Learned statistics on [[1, 5], [2, 5], [3, 5]]")
    print(f"  mean_  = {scaler.mean_}")
    print(f"  var_   = {np.round(scaler.var_, 4)}  (population variance, ddof=0)")
    print(f"  scale_ = {np.round(scaler.scale_, 4)}  (the constant column keeps 1)")
    print(f"  transform:\n{np.round(scaler.transform(X), 3)}")


def show_knn() -> None:
    """Compare kNN accuracy on raw and standardized features."""
    X, y = make_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=0, stratify=y
    )

    raw = KNeighborsClassifier(n_neighbors=5).fit(X_train, y_train)

    # Fit the scaler on the training split only. Fitting it on all the data
    # would let the test samples influence the mean and standard deviation:
    # information leaks from the test set into the model, and the test score
    # becomes optimistic.
    scaler = StandardScaler().fit(X_train)
    scaled = KNeighborsClassifier(n_neighbors=5).fit(scaler.transform(X_train), y_train)

    print("\nkNN with a feature in metres and a feature in grams")
    print(f"  raw features:          test accuracy = {raw.score(X_test, y_test):.3f}")
    print(
        f"  standardized features: test accuracy = "
        f"{scaled.score(scaler.transform(X_test), y_test):.3f}"
    )


def fit_and_describe(X: NDArray[np.float64], y: NDArray[np.int64]) -> str:
    """Fit logistic regression with a fixed budget and describe how it went."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = LogisticRegression(alpha=1.0, learning_rate=0.1, max_iter=5000).fit(
            X, y
        )
    if any(issubclass(w.category, ConvergenceWarning) for w in caught):
        return f"did NOT converge in {model.n_iter_} iterations (max_iter reached)"
    return f"converged in {model.n_iter_} iterations"


def show_gradient_descent() -> None:
    """Compare gradient descent with and without standardization."""
    X, y = make_data()
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.25, random_state=0, stratify=y
    )
    # Express the mass in kilograms for this part: in grams, plain gradient
    # descent would simply diverge at this learning rate.
    X_train = X_train * np.array([1.0, 1e-3])
    scaler = StandardScaler().fit(X_train)

    print("\nGradient descent (logistic regression, learning_rate=0.1)")
    print(f"  raw features:          {fit_and_describe(X_train, y_train)}")
    scaled = scaler.transform(X_train)
    print(f"  standardized features: {fit_and_describe(scaled, y_train)}")


def compare_with_sklearn() -> None:
    """Compare the learned statistics with scikit-learn's."""
    X, _ = make_data()
    ours = StandardScaler().fit(X)

    print("\nAgreement with scikit-learn")
    try:
        # scikit-learn is only a dev dependency, so this part is optional.
        from sklearn.preprocessing import StandardScaler as SklearnScaler

        reference = SklearnScaler().fit(X)
        gap = np.abs(ours.transform(X) - reference.transform(X)).max()
        print(f"  largest difference between transformed values: {gap:.1e}")
    except ImportError:
        print("  (scikit-learn not installed: skipping the reference)")


def main() -> None:
    """Run all the demonstrations."""
    show_statistics()
    show_knn()
    show_gradient_descent()
    compare_with_sklearn()


if __name__ == "__main__":
    main()
