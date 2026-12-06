"""k-nearest neighbors: classification, regression, k and feature scaling.

Run with ``uv run python examples/knn.py``.

1. Classify two noisy clusters, with string labels, and read probabilities.
2. Regress a noisy sine curve, with uniform and inverse-distance weights.
3. The effect of ``n_neighbors``: small k overfits (low bias, high variance),
   large k underfits (high bias, low variance).
4. Why features must be scaled: a feature with a large range dominates the
   distance and drowns out the informative one.
5. Timing of ``predict`` here and in scikit-learn, when it is installed.
"""

import time
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from mlfs.neighbors import KNeighborsClassifier, KNeighborsRegressor


def make_clusters(
    n_samples: int, seed: int
) -> tuple[NDArray[np.float64], NDArray[np.str_]]:
    """Two overlapping Gaussian clusters labelled "cat" and "dog"."""
    rng = np.random.default_rng(seed)
    is_dog = rng.random(n_samples) < 0.5
    centers = np.where(is_dog[:, None], [1.0, 1.0], [-1.0, -1.0])
    X = centers + rng.normal(size=(n_samples, 2))
    return X, np.where(is_dog, "dog", "cat")


def make_sine(
    n_samples: int, seed: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Draw a noisy sine curve on [0, 2 * pi]."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 2 * np.pi, size=(n_samples, 1))
    return X, np.sin(X[:, 0]) + 0.3 * rng.normal(size=n_samples)


def classification_demo() -> None:
    """Classify two clusters and read probabilities and neighbors."""
    print("1. Classification")
    X_train, y_train = make_clusters(200, seed=0)
    X_test, y_test = make_clusters(200, seed=1)

    model = KNeighborsClassifier(n_neighbors=7).fit(X_train, y_train)
    print(f"   classes: {model.classes_.tolist()}")
    print(f"   test accuracy: {model.score(X_test, y_test):.3f}")
    point = np.array([[0.5, 0.5]])
    proba = model.predict_proba(point)[0]
    print(f"   P(cat), P(dog) at {point[0].tolist()}: {proba.round(3).tolist()}")
    distances, indices = model.kneighbors(point, n_neighbors=3)
    print(f"   its 3 nearest training samples: {indices[0].tolist()}")
    print(f"   at distances: {distances[0].round(3).tolist()}")


def regression_demo() -> None:
    """Compare uniform and inverse-distance weights."""
    print("\n2. Regression on a noisy sine curve")
    X_train, y_train = make_sine(100, seed=0)
    X_test, y_test = make_sine(300, seed=1)

    for weights in ("uniform", "distance"):
        model = KNeighborsRegressor(n_neighbors=5, weights=weights)
        model.fit(X_train, y_train)
        print(f"   weights={weights!r:11} test R^2: {model.score(X_test, y_test):.3f}")


def n_neighbors_demo() -> None:
    """Show how train and test R^2 change with k."""
    print("\n3. Bias and variance: the effect of n_neighbors")
    print("   k = 1 memorizes the noise; a huge k predicts nearly the global mean.")
    X_train, y_train = make_sine(100, seed=0)
    X_test, y_test = make_sine(300, seed=1)

    print("   k     train R^2   test R^2")
    for k in (1, 3, 10, 30, 100):
        model = KNeighborsRegressor(n_neighbors=k).fit(X_train, y_train)
        train, test = model.score(X_train, y_train), model.score(X_test, y_test)
        print(f"   {k:<5} {train:9.3f} {test:10.3f}")


def scaling_demo() -> None:
    """Show a large-range noise feature dominating raw distances."""
    print("\n4. Feature scaling")
    rng = np.random.default_rng(0)

    def sample(n: int) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
        # Feature 0 decides the class; feature 1 is pure noise but measured in
        # units a thousand times larger, so it dominates raw distances.
        signal = rng.normal(size=n)
        noise = 1000 * rng.normal(size=n)
        return np.column_stack([signal, noise]), (signal > 0).astype(np.int64)

    X_train, y_train = sample(300)
    X_test, y_test = sample(300)

    raw = KNeighborsClassifier().fit(X_train, y_train)
    print(f"   raw features        accuracy: {raw.score(X_test, y_test):.3f}")

    # Standardize with statistics of the training set only.
    mean, std = X_train.mean(axis=0), X_train.std(axis=0)
    scaled = KNeighborsClassifier().fit((X_train - mean) / std, y_train)
    accuracy = scaled.score((X_test - mean) / std, y_test)
    print(f"   standardized        accuracy: {accuracy:.3f}")


def timing_demo() -> None:
    """Time predict against scikit-learn, if it is installed."""
    print("\n5. Timing of predict against scikit-learn")
    try:
        from sklearn.neighbors import KNeighborsClassifier as SklearnClassifier
    except ImportError:
        print("   scikit-learn is not installed; skipping the comparison.")
        return

    rng = np.random.default_rng(0)
    X = rng.normal(size=(5000, 10))
    y = (X[:, 0] + X[:, 1] > 0).astype(np.int64)
    queries = rng.normal(size=(1000, 10))

    def best_time(predict: Callable[[NDArray[np.float64]], object]) -> float:
        times = []
        for _ in range(3):
            start = time.perf_counter()
            predict(queries)
            times.append(time.perf_counter() - start)
        return min(times)

    ours = KNeighborsClassifier().fit(X, y)
    theirs = SklearnClassifier(algorithm="brute").fit(X, y)
    agree = bool(np.array_equal(ours.predict(queries), theirs.predict(queries)))
    print(f"   predictions agree: {agree}")
    print(f"   mlfs         : {best_time(ours.predict) * 1000:8.1f} ms")
    print(f"   scikit-learn : {best_time(theirs.predict) * 1000:8.1f} ms")
    print("   (mlfs computes exact differences feature by feature; scikit-learn")
    print("   uses a BLAS matrix product, faster but less exact for close points.)")


if __name__ == "__main__":
    classification_demo()
    regression_demo()
    n_neighbors_demo()
    scaling_demo()
    timing_demo()
