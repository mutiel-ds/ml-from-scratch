"""Gaussian naive Bayes: probabilities, priors and variance smoothing.

Run with ``uv run python examples/naive_bayes.py``.

1. Classify two overlapping Gaussian clusters and read the posteriors.
2. How the class priors shift the decision for an ambiguous point.
3. Why ``var_smoothing`` matters when a feature is constant in a class.
4. Probabilities far from the data stay well defined (log-space arithmetic).
5. Agreement with scikit-learn's ``GaussianNB`` when it is installed.
"""

import numpy as np
from numpy.typing import NDArray

from mlfs.naive_bayes import GaussianNB


def make_clusters(
    n_samples: int = 300,
) -> tuple[NDArray[np.float64], NDArray[np.str_]]:
    """Three overlapping Gaussian clusters labelled "cat", "dog" and "fox"."""
    rng = np.random.default_rng(0)
    kind = rng.integers(0, 3, size=n_samples)
    centers = np.array([[-2.0, 0.0], [2.0, 0.0], [0.0, 2.5]])
    scales = np.array([[1.0, 1.0], [0.5, 1.5], [1.0, 0.5]])
    X = centers[kind] + scales[kind] * rng.normal(size=(n_samples, 2))
    y = np.array(["cat", "dog", "fox"])[kind]
    return X, y


def show_classification() -> None:
    """Fit on string labels, print what was learned and a few posteriors."""
    X, y = make_clusters()
    model = GaussianNB().fit(X, y)
    print("1. Classification")
    print(f"  classes: {model.classes_.tolist()}, counts: {model.class_count_}")
    print(f"  means per class:\n{np.round(model.theta_, 2)}")
    print(f"  training accuracy: {model.score(X, y):.3f}")
    points = np.array([[-2.0, 0.0], [0.0, 1.0]])
    print(f"  P(class | x) for {points.tolist()}:")
    print(np.round(model.predict_proba(points), 3))


def show_priors() -> None:
    """Show that one borderline point is classified differently under other priors."""
    X, y = make_clusters()
    point = np.array([[0.7, 0.0]])  # near the "cat"/"dog" boundary
    print("2. Priors")
    for name, priors in [
        ("empirical", None),
        ("favour cat", [0.8, 0.1, 0.1]),
        ("favour dog", [0.1, 0.8, 0.1]),
    ]:
        model = GaussianNB(priors=priors).fit(X, y)
        proba = np.round(model.predict_proba(point)[0], 3)
        print(f"  {name:>10}: predicts {model.predict(point)[0]}, P = {proba}")


def show_var_smoothing() -> None:
    """Show what happens when a feature is constant within a class."""
    rng = np.random.default_rng(1)
    X = np.column_stack(
        [
            np.r_[rng.normal(0, 1, 20), rng.normal(2, 1, 20)],
            np.r_[np.zeros(20), rng.normal(0, 1, 20)],
        ]
    )
    y = np.array([0] * 20 + [1] * 20)
    print("3. var_smoothing")
    try:
        GaussianNB(var_smoothing=0.0).fit(X, y)
    except ValueError as exc:
        print(f"  var_smoothing=0 fails: {exc}")
    model = GaussianNB().fit(X, y)
    print(f"  default: epsilon_ = {model.epsilon_:.2e}, variances:\n{model.var_}")
    # The tiny variance makes this feature decisive: any deviation from 0
    # rules out class 0, so a larger smoothing makes the model less brittle.
    query = np.array([[0.0, 0.05]])
    for smoothing in (1e-9, 1e-1):
        model = GaussianNB(var_smoothing=smoothing).fit(X, y)
        proba = np.round(model.predict_proba(query)[0], 3)
        print(
            f"  var_smoothing={smoothing:g}: P(class | {query[0].tolist()}) = {proba}"
        )


def show_far_points() -> None:
    """Posteriors of points far from every class do not become 0/0."""
    X, y = make_clusters()
    model = GaussianNB().fit(X, y)
    far = np.array([[500.0, -300.0]])
    print("4. Far-away point")
    print(f"  predict_proba: {model.predict_proba(far)[0]}")
    print(f"  predict_log_proba: {np.round(model.predict_log_proba(far)[0], 1)}")


def compare_with_sklearn() -> None:
    """Compare fitted parameters and posteriors with scikit-learn's."""
    print("5. scikit-learn")
    try:
        from sklearn.naive_bayes import GaussianNB as SklearnGaussianNB

        X, y = make_clusters()
        ours = GaussianNB().fit(X, y)
        reference = SklearnGaussianNB().fit(X, y)
        print(f"  same means: {np.allclose(ours.theta_, reference.theta_)}")
        print(f"  same variances: {np.allclose(ours.var_, reference.var_)}")
        same = np.allclose(ours.predict_proba(X), reference.predict_proba(X))
        print(f"  same posteriors: {same}")
    except ImportError:
        print("  scikit-learn is not installed; skipping the comparison.")


def main() -> None:
    """Run every demonstration."""
    show_classification()
    show_priors()
    show_var_smoothing()
    show_far_points()
    compare_with_sklearn()


if __name__ == "__main__":
    main()
