"""Decision trees: classification, regression, overfitting and the learned rules.

Run with ``uv run python examples/decision_tree.py``.

1. Classify three noisy classes, with string labels, and print the tree.
2. Regress a noisy sine curve: a tree is a piecewise constant function.
3. Overfitting: training against test accuracy as ``max_depth`` grows.
4. Which features does the tree use? ``feature_importances_``.
5. Timing of ``fit`` here and in scikit-learn, when it is installed.
"""

import time
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from mlfs.tree import DecisionTreeClassifier, DecisionTreeRegressor


def make_blobs(
    n_samples: int, seed: int
) -> tuple[NDArray[np.float64], NDArray[np.str_]]:
    """Three overlapping Gaussian clusters plus one feature of pure noise."""
    rng = np.random.default_rng(seed)
    centers = np.array([[0.0, 0.0], [2.5, 0.0], [1.25, 2.2]])
    names = np.array(["setosa", "versicolor", "virginica"])
    which = rng.integers(0, 3, size=n_samples)
    informative = centers[which] + rng.normal(scale=0.9, size=(n_samples, 2))
    noise = rng.normal(size=(n_samples, 1))
    return np.hstack([informative, noise]), names[which]


def make_sine(
    n_samples: int, seed: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Draw a noisy sine curve on [0, 2 * pi]."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 2 * np.pi, size=(n_samples, 1))
    return X, np.sin(X[:, 0]) + 0.3 * rng.normal(size=n_samples)


def split(
    X: NDArray[np.float64], y: NDArray[np.generic], train_fraction: float, seed: int
) -> tuple[
    NDArray[np.float64], NDArray[np.float64], NDArray[np.generic], NDArray[np.generic]
]:
    """Shuffle the rows and split them in two, by hand."""
    order = np.random.default_rng(seed).permutation(len(X))
    n_train = int(train_fraction * len(X))
    train, test = order[:n_train], order[n_train:]
    return X[train], X[test], y[train], y[test]


def format_tree(
    model: DecisionTreeClassifier | DecisionTreeRegressor,
    feature_names: list[str],
    class_names: list[str] | None = None,
) -> str:
    """Return the learned tree as indented text, read from ``tree_``."""
    tree = model.tree_
    lines: list[str] = []

    def describe_leaf(node: int) -> str:
        n = tree.n_node_samples[node]
        if class_names is None:
            return f"value = {tree.value[node, 0]:.2f}  (n = {n})"
        label = class_names[int(np.argmax(tree.value[node]))]
        return f"class = {label}  (n = {n})"

    def walk(node: int, depth: int) -> None:
        indent = "|   " * depth
        if tree.children_left[node] == -1:
            lines.append(f"{indent}{describe_leaf(node)}")
            return
        name = feature_names[tree.feature[node]]
        lines.append(f"{indent}if {name} <= {tree.threshold[node]:.2f}:")
        walk(int(tree.children_left[node]), depth + 1)
        lines.append(f"{indent}else:")
        walk(int(tree.children_right[node]), depth + 1)

    walk(0, 0)
    return "\n".join(lines)


def classification_demo() -> None:
    """Fit a small tree on three noisy classes and print its rules."""
    print("1. Classification with string labels")
    X, y = make_blobs(300, seed=0)
    X_train, X_test, y_train, y_test = split(X, y, 0.7, seed=1)

    model = DecisionTreeClassifier(max_depth=3, min_samples_leaf=5).fit(
        X_train, y_train
    )
    print(f"   classes: {model.classes_.tolist()}")
    print(f"   test accuracy: {model.score(X_test, y_test):.3f}")
    print(f"   depth {model.get_depth()}, {model.get_n_leaves()} leaves")
    print(
        "   predict_proba of the first test sample:",
        model.predict_proba(X_test[:1]).round(2).tolist()[0],
    )
    print("   the learned tree:")
    names = ["x0", "x1", "noise"]
    for line in format_tree(model, names, model.classes_.tolist()).splitlines():
        print("   " + line)


def regression_demo() -> None:
    """Fit regression trees of growing depth to a noisy sine curve."""
    print("\n2. Regression: a piecewise constant fit")
    X, y = make_sine(200, seed=0)
    grid = np.linspace(0, 2 * np.pi, 9)[:, None]
    for depth in (1, 2, 3):
        model = DecisionTreeRegressor(max_depth=depth).fit(X, y)
        predictions = ", ".join(f"{v:5.2f}" for v in model.predict(grid))
        print(
            f"   max_depth={depth}: {model.get_n_leaves()} leaves; "
            f"predictions on a grid: {predictions}"
        )
    print(
        "   true sine on the grid: "
        + ", ".join(f"{v:5.2f}" for v in np.sin(grid[:, 0]))
    )


def overfitting_demo() -> None:
    """Deeper trees fit the training set better and eventually the noise."""
    print("\n3. Overfitting as max_depth grows")
    X, y = make_blobs(400, seed=2)
    X_train, X_test, y_train, y_test = split(X, y, 0.5, seed=3)
    print("   max_depth   leaves   train acc   test acc")
    for depth in (1, 2, 3, 4, 6, 8, 12, None):
        model = DecisionTreeClassifier(max_depth=depth).fit(X_train, y_train)
        label = "None" if depth is None else str(depth)
        print(
            f"   {label:>9}   {model.get_n_leaves():6d}   "
            f"{model.score(X_train, y_train):9.3f}   {model.score(X_test, y_test):8.3f}"
        )
    print("   Training accuracy reaches 1.0 without limits; test accuracy does not.")


def importance_demo() -> None:
    """Show that the pure-noise feature gets almost no importance."""
    print("\n4. Feature importances")
    X, y = make_blobs(500, seed=4)
    model = DecisionTreeClassifier(max_depth=4, min_samples_leaf=5).fit(X, y)
    for name, value in zip(
        ["x0", "x1", "noise"], model.feature_importances_, strict=True
    ):
        print(f"   {name:>5}: {value:.3f}")


def timing_demo() -> None:
    """Time fit against scikit-learn, if it is installed."""
    print("\n5. Timing of fit against scikit-learn")
    try:
        from sklearn.tree import DecisionTreeClassifier as SklearnClassifier
    except ImportError:
        print("   scikit-learn is not installed; skipping the comparison.")
        return

    X, y = make_blobs(5000, seed=5)

    def best_time(fit: Callable[[], object]) -> float:
        times = []
        for _ in range(3):
            start = time.perf_counter()
            fit()
            times.append(time.perf_counter() - start)
        return min(times)

    ours = DecisionTreeClassifier(max_depth=8)
    theirs = SklearnClassifier(max_depth=8, random_state=0)
    print(f"   mlfs         : {best_time(lambda: ours.fit(X, y)) * 1000:8.1f} ms")
    print(f"   scikit-learn : {best_time(lambda: theirs.fit(X, y)) * 1000:8.1f} ms")
    print("   (scikit-learn runs its split search in compiled Cython; mlfs uses")
    print("   vectorized NumPy per node and feature.)")


if __name__ == "__main__":
    classification_demo()
    regression_demo()
    overfitting_demo()
    importance_demo()
    timing_demo()
