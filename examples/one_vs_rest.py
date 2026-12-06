"""One-vs-rest: turning binary classifiers into a multiclass one.

Run with ``uv run python examples/one_vs_rest.py``.

1. One-vs-rest logistic regression against softmax regression on four classes:
   accuracy, and how their probabilities differ.
2. Wrapping a non-linear base: a decision tree handles classes that no linear
   model can separate from the rest.
3. What a one-vs-rest model holds: one binary estimator per class.
4. Agreement with scikit-learn's ``OneVsRestClassifier`` when it is installed.
"""

import warnings

import numpy as np
from numpy.typing import NDArray

from mlfs.exceptions import ConvergenceWarning
from mlfs.linear_model import LogisticRegression
from mlfs.model_selection import train_test_split
from mlfs.multiclass import OneVsRestClassifier
from mlfs.preprocessing import StandardScaler
from mlfs.tree import DecisionTreeClassifier

Floats = NDArray[np.float64]


def make_blobs(n_samples: int = 400) -> tuple[Floats, NDArray[np.str_]]:
    """Four overlapping Gaussian clusters, with one smaller than the others."""
    rng = np.random.default_rng(0)
    kind = rng.choice(4, size=n_samples, p=[0.4, 0.3, 0.2, 0.1])
    centers = np.array([[-2.0, -2.0], [2.0, -2.0], [2.0, 2.0], [-2.0, 2.0]])
    X = centers[kind] + 1.3 * rng.normal(size=(n_samples, 2))
    y = np.array(["north", "east", "south", "west"])[kind]
    return X, y


def make_rings(n_samples: int = 600) -> tuple[Floats, NDArray[np.int64]]:
    """Three concentric rings: no line separates the middle one from the rest."""
    rng = np.random.default_rng(1)
    y = rng.integers(0, 3, size=n_samples)
    radius = 1.0 + 1.5 * y + 0.3 * rng.normal(size=n_samples)
    angle = rng.uniform(0, 2 * np.pi, size=n_samples)
    X = np.column_stack([radius * np.cos(angle), radius * np.sin(angle)])
    return X, y


def split_and_scale(
    X: Floats, y: NDArray[np.generic]
) -> tuple[Floats, Floats, NDArray[np.generic], NDArray[np.generic]]:
    """Stratified split; the scaler only sees the training part."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=0, stratify=y
    )
    scaler = StandardScaler().fit(X_train)
    return scaler.transform(X_train), scaler.transform(X_test), y_train, y_test


def show_against_softmax() -> None:
    """Fit both strategies on the same data and compare accuracy and probabilities."""
    X_train, X_test, y_train, y_test = split_and_scale(*make_blobs())
    with warnings.catch_warnings():
        # Overlapping classes converge slowly; the accuracy is what matters here.
        warnings.simplefilter("ignore", ConvergenceWarning)
        softmax = LogisticRegression(max_iter=5000).fit(X_train, y_train)
        ovr = OneVsRestClassifier(LogisticRegression(max_iter=5000)).fit(
            X_train, y_train
        )

    print("1. One-vs-rest against softmax regression (4 classes)")
    print(f"  softmax test accuracy:     {softmax.score(X_test, y_test):.3f}")
    print(f"  one-vs-rest test accuracy: {ovr.score(X_test, y_test):.3f}")

    # Softmax is trained for all classes at once; one-vs-rest rescales four
    # independent answers, so its probabilities are less sharp.
    p_softmax = softmax.predict_proba(X_test)
    p_ovr = ovr.predict_proba(X_test)
    print(f"  mean top probability, softmax:     {p_softmax.max(axis=1).mean():.3f}")
    print(f"  mean top probability, one-vs-rest: {p_ovr.max(axis=1).mean():.3f}")
    print(f"  classes: {ovr.classes_.tolist()}")
    point = np.array([[0.0, 0.0]])
    print("  probabilities at the center of the data:")
    print(f"    softmax:     {np.round(softmax.predict_proba(point)[0], 3)}")
    print(f"    one-vs-rest: {np.round(ovr.predict_proba(point)[0], 3)}")
    # Each class has its own binary problem with fewer positives than negatives.
    positives = [(y_train == c).mean() for c in ovr.classes_]
    print(f"  share of positives per binary problem: {np.round(positives, 2)}")


def show_non_linear_base() -> None:
    """Show a decision tree inside one-vs-rest separating what a line cannot."""
    X_train, X_test, y_train, y_test = split_and_scale(*make_rings())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        linear = OneVsRestClassifier(LogisticRegression(max_iter=5000))
        linear.fit(X_train, y_train)
    tree = OneVsRestClassifier(DecisionTreeClassifier(max_depth=4))
    tree.fit(X_train, y_train)

    print("2. A non-linear base on three concentric rings")
    print(f"  logistic base test accuracy: {linear.score(X_test, y_test):.3f}")
    print(f"  tree base test accuracy:     {tree.score(X_test, y_test):.3f}")


def show_estimators() -> None:
    """Show that the given estimator is a template and never fitted."""
    X_train, _, y_train, _ = split_and_scale(*make_blobs())
    template = DecisionTreeClassifier(max_depth=2)
    ovr = OneVsRestClassifier(template).fit(X_train, y_train)

    print("3. Inside the model")
    print(f"  binary estimators: {len(ovr.estimators_)} for {ovr.n_classes_} classes")
    print(f"  the template was fitted: {hasattr(template, 'classes_')}")
    print(f"  the copies share its settings: {ovr.estimators_[0]!r}")
    # With two classes, a second estimator would only mirror the first.
    two = OneVsRestClassifier(template).fit(X_train, np.where(y_train == "east", 1, 0))
    print(f"  binary estimators for 2 classes: {len(two.estimators_)}")


def compare_with_sklearn() -> None:
    """Compare predictions and probabilities with scikit-learn's version."""
    print("4. scikit-learn")
    try:
        from sklearn.multiclass import OneVsRestClassifier as SklearnOneVsRest
        from sklearn.tree import DecisionTreeClassifier as SklearnTree

        X_train, X_test, y_train, _ = split_and_scale(*make_blobs())
        ours = OneVsRestClassifier(DecisionTreeClassifier(max_depth=4))
        ours.fit(X_train, y_train)
        theirs = SklearnOneVsRest(SklearnTree(max_depth=4)).fit(X_train, y_train)
        same_labels = np.array_equal(ours.predict(X_test), theirs.predict(X_test))
        print(f"  same predictions: {same_labels}")
        # Tree leaves can give every class probability 0 far from the data,
        # where the two libraries treat the row differently; compare the rest.
        p_ours, p_theirs = ours.predict_proba(X_test), theirs.predict_proba(X_test)
        covered = p_theirs.sum(axis=1) > 0
        print(
            f"  same probabilities: {np.allclose(p_ours[covered], p_theirs[covered])}"
        )
    except ImportError:
        print("  scikit-learn is not installed; skipping the comparison.")


def main() -> None:
    """Run every demonstration."""
    show_against_softmax()
    show_non_linear_base()
    show_estimators()
    compare_with_sklearn()


if __name__ == "__main__":
    main()
