"""Tests for mlfs.multiclass.OneVsRestClassifier."""

import re
from typing import Any, Self

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from sklearn.linear_model import LogisticRegression as SklearnLogisticRegression
from sklearn.multiclass import OneVsRestClassifier as SklearnOneVsRest
from sklearn.naive_bayes import GaussianNB as SklearnGaussianNB
from sklearn.neighbors import KNeighborsClassifier as SklearnKNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier as SklearnDecisionTreeClassifier

from mlfs._typing import ArrayLike, FloatArray, NDArray
from mlfs.base import BaseClassifier, check_is_fitted
from mlfs.exceptions import NotFittedError
from mlfs.linear_model import LinearRegression, LogisticRegression
from mlfs.multiclass import OneVsRestClassifier
from mlfs.naive_bayes import GaussianNB
from mlfs.neighbors import KNeighborsClassifier
from mlfs.tree import DecisionTreeClassifier
from mlfs.utils.estimator_checks import check_estimator
from mlfs.utils.validation import (
    check_array,
    check_n_features,
    check_X_y,
    encode_labels,
)

# --- Test-only binary classifiers --------------------------------------------
# Each exposes a single way to score the positive class, to test which one the
# meta-estimator picks. They work on the first feature only, and their scores
# are simple enough to compute by hand.


class _Proximity(BaseClassifier):
    """Base for the toy classifiers: remembers the means of both classes."""

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        X_arr, y_arr = check_X_y(X, y, y_numeric=False)
        self.classes_, indices = encode_labels(y_arr)
        self.n_features_in_ = X_arr.shape[1]
        self.negative_mean_ = float(X_arr[indices == 0, 0].mean())
        self.positive_mean_ = float(X_arr[indices == 1, 0].mean())
        return self

    def _x(self, X: ArrayLike) -> FloatArray:
        check_is_fitted(self)
        X_arr = check_array(X)
        check_n_features(X_arr, self.n_features_in_)
        return X_arr[:, 0]


class _DecisionOnly(_Proximity):
    """Has a ``decision_function``: distance to the negative mean minus the positive."""

    def decision_function(self, X: ArrayLike) -> FloatArray:
        x = self._x(X)
        return np.abs(x - self.negative_mean_) - np.abs(x - self.positive_mean_)

    def predict(self, X: ArrayLike) -> NDArray[Any]:
        return (self.decision_function(X) > 0).astype(np.intp)


class _ProbaOnly(_Proximity):
    """Has ``predict_proba`` with P(positive) = max(0, 1 - |x - positive mean| / 4)."""

    def predict_proba(self, X: ArrayLike) -> FloatArray:
        p = np.maximum(0.0, 1 - np.abs(self._x(X) - self.positive_mean_) / 4)
        return np.column_stack([1 - p, p])

    def predict(self, X: ArrayLike) -> NDArray[Any]:
        return self.predict_proba(X).argmax(axis=1)


class _PredictOnly(_Proximity):
    """Has neither ``decision_function`` nor ``predict_proba``."""

    def predict(self, X: ArrayLike) -> NDArray[Any]:
        return np.zeros(len(self._x(X)), dtype=np.intp)


_X_LINE = [[-3.0], [0.0], [3.0]]
_Y_LINE = ["a", "b", "c"]


def _blobs(n_classes: int, seed: int = 0) -> tuple[FloatArray, NDArray[np.intp]]:
    """Overlapping 2D Gaussian blobs, 30 samples per class, centers on a circle."""
    rng = np.random.default_rng(seed)
    angles = 2 * np.pi * np.arange(n_classes) / n_classes
    centers = 2.5 * np.column_stack([np.cos(angles), np.sin(angles)])
    y = np.repeat(np.arange(n_classes), 30)
    X = centers[y] + rng.normal(size=(len(y), 2))
    return X, y


# --- Contract ---------------------------------------------------------------

# pytest turns a ConvergenceWarning into an error, and check_estimator's data is
# linearly separable, so logistic regression needs many more than the default
# 1000 iterations (see the same note in test_logistic_regression.py).


@pytest.mark.parametrize(
    "estimator",
    [
        OneVsRestClassifier(LogisticRegression(max_iter=10_000)),
        OneVsRestClassifier(GaussianNB()),
        OneVsRestClassifier(KNeighborsClassifier()),
        OneVsRestClassifier(DecisionTreeClassifier()),
    ],
    ids=["logistic", "naive-bayes", "knn", "tree"],
)
def test_one_vs_rest_satisfies_estimator_contract(
    estimator: OneVsRestClassifier,
) -> None:
    check_estimator(estimator)


@pytest.mark.filterwarnings("ignore::mlfs.exceptions.ConvergenceWarning")
def test_one_vs_rest_with_default_estimator_satisfies_estimator_contract() -> None:
    # The default logistic regression does not converge in 1000 steps on this
    # separable data; the warning is not what this test is about.
    check_estimator(OneVsRestClassifier())


# --- Known answers ----------------------------------------------------------


def test_decision_function_with_only_decision_function_stacks_hand_scores() -> None:
    # At x = 0 the three binary problems have (negative mean, positive mean):
    # a: (1.5, -3) -> |0 - 1.5| - |0 + 3| = -1.5
    # b: (0, 0)    -> 0 - 0 = 0
    # c: (-1.5, 3) -> |0 + 1.5| - |0 - 3| = -1.5
    model = OneVsRestClassifier(_DecisionOnly()).fit(_X_LINE, _Y_LINE)

    scores = model.decision_function([[0.0]])
    pred = model.predict([[0.0], [-3.0], [3.0]])

    np.testing.assert_allclose(scores, [[-1.5, 0.0, -1.5]], rtol=1e-12)
    np.testing.assert_array_equal(pred, ["b", "a", "c"])


def test_decision_only_base_has_no_predict_proba() -> None:
    model = OneVsRestClassifier(_DecisionOnly()).fit(_X_LINE, _Y_LINE)

    assert not hasattr(model, "predict_proba")
    with pytest.raises(AttributeError, match="no predict_proba"):
        model.predict_proba  # noqa: B018


def test_proba_only_base_scores_with_positive_column_and_normalizes_rows() -> None:
    # P(positive) at x = 0 for positive means -3, 0, 3: 1 - 3/4, 1, 1 - 3/4,
    # that is 0.25, 1, 0.25; they sum to 1.5, so the row is [1/6, 2/3, 1/6].
    model = OneVsRestClassifier(_ProbaOnly()).fit(_X_LINE, _Y_LINE)

    proba = model.predict_proba([[0.0]])
    scores = model.predict([[-3.0], [0.0], [3.0]])

    np.testing.assert_allclose(proba, [[1 / 6, 2 / 3, 1 / 6]], rtol=1e-12)
    # Reading column 0 (the negative class) instead would reverse these.
    np.testing.assert_array_equal(scores, ["a", "b", "c"])


def test_proba_only_base_decision_function_falls_back_to_positive_probabilities() -> (
    None
):
    # The scores are the positive probabilities of the previous test, not
    # normalized: 0.25, 1, 0.25.
    model = OneVsRestClassifier(_ProbaOnly()).fit(_X_LINE, _Y_LINE)

    scores = model.decision_function([[0.0]])

    np.testing.assert_allclose(scores, [[0.25, 1.0, 0.25]], rtol=1e-12)


def test_predict_proba_when_every_estimator_gives_zero_is_uniform() -> None:
    # At x = 10 every positive probability is max(0, 1 - 7/4) = 0 (or less).
    model = OneVsRestClassifier(_ProbaOnly()).fit(_X_LINE, _Y_LINE)

    proba = model.predict_proba([[10.0], [0.0]])

    np.testing.assert_allclose(proba[0], [1 / 3, 1 / 3, 1 / 3], rtol=1e-12)
    # The other row is still normalized by its own total.
    np.testing.assert_allclose(proba[1], [1 / 6, 2 / 3, 1 / 6], rtol=1e-12)


def test_two_classes_with_decision_function_uses_single_estimator() -> None:
    # Negative mean -3, positive mean 3. At x = 2: |2 + 3| - |2 - 3| = 4; at
    # x = -1: |-1 + 3| - |-1 - 3| = 2 - 4 = -2.
    model = OneVsRestClassifier(_DecisionOnly()).fit([[-3.0], [3.0]], ["a", "b"])

    scores = model.decision_function([[2.0], [-1.0]])

    assert len(model.estimators_) == 1
    np.testing.assert_allclose(scores, [4.0, -2.0], rtol=1e-12)
    np.testing.assert_array_equal(model.predict([[2.0], [-1.0]]), ["b", "a"])


def test_two_classes_with_proba_returns_estimators_probabilities() -> None:
    # Positive mean 3: P(positive) is 1 - |x - 3| / 4, clipped at 0.
    model = OneVsRestClassifier(_ProbaOnly()).fit([[-3.0], [3.0]], [0, 1])

    proba = model.predict_proba([[1.0], [3.0], [-1.0]])

    np.testing.assert_allclose(proba, [[0.5, 0.5], [0.0, 1.0], [1.0, 0.0]], atol=1e-12)


def test_gaussian_nb_on_separated_clusters_predicts_each_cluster() -> None:
    X = [[-3.0], [-2.0], [0.0], [1.0], [3.0], [4.0]]
    y = [1, 1, 2, 2, 3, 3]
    model = OneVsRestClassifier(GaussianNB()).fit(X, y)

    pred = model.predict([[-2.5], [0.5], [3.5]])

    np.testing.assert_array_equal(pred, [1, 2, 3])


@pytest.mark.filterwarnings("ignore::mlfs.exceptions.ConvergenceWarning")
def test_logistic_base_on_symmetric_line_gives_symmetric_scores() -> None:
    # Mirroring x -> -x swaps the first and third classes, so at x = 0 their
    # scores must be equal, and the middle class is the most likely.
    model = OneVsRestClassifier(LogisticRegression(max_iter=20_000))
    model.fit(_X_LINE, _Y_LINE)

    scores = model.decision_function([[0.0]])[0]

    np.testing.assert_allclose(scores[0], scores[2], rtol=1e-9)
    assert scores[1] > scores[0]
    np.testing.assert_array_equal(model.predict(_X_LINE), _Y_LINE)


# --- Reference: scikit-learn --------------------------------------------------


@pytest.mark.parametrize("n_classes", [2, 3, 4])
@pytest.mark.parametrize(
    ("ours", "theirs"),
    [
        (GaussianNB(), SklearnGaussianNB()),
        (
            KNeighborsClassifier(n_neighbors=7),
            SklearnKNeighborsClassifier(n_neighbors=7),
        ),
    ],
    ids=["naive-bayes", "knn"],
)
def test_predictions_and_probabilities_match_scikit_learn(
    n_classes: int, ours: BaseClassifier, theirs: Any
) -> None:
    X, y = _blobs(n_classes)
    X_new = np.random.default_rng(1).normal(scale=3.0, size=(40, 2))

    model = OneVsRestClassifier(ours).fit(X, y)
    reference = SklearnOneVsRest(theirs).fit(X, y)

    np.testing.assert_array_equal(model.predict(X_new), reference.predict(X_new))
    # Closed-form models: any difference would be a bug, not a solver tolerance.
    np.testing.assert_allclose(
        model.predict_proba(X_new),
        reference.predict_proba(X_new),
        rtol=1e-7,
        atol=1e-12,
    )


@pytest.mark.parametrize("n_classes", [2, 3, 4])
def test_tree_predictions_and_probabilities_match_scikit_learn(n_classes: int) -> None:
    X, y = _blobs(n_classes)
    # Training samples only: far from the data a tree can give zero to every
    # class, where scikit-learn returns zeros and this library a uniform row.
    model = OneVsRestClassifier(DecisionTreeClassifier(max_depth=3)).fit(X, y)
    reference = SklearnOneVsRest(SklearnDecisionTreeClassifier(max_depth=3)).fit(X, y)

    np.testing.assert_array_equal(model.predict(X), reference.predict(X))
    np.testing.assert_allclose(
        model.predict_proba(X),
        reference.predict_proba(X),
        rtol=1e-7,
    )


@pytest.mark.parametrize("n_classes", [2, 3, 4])
def test_logistic_decision_function_matches_scikit_learn(n_classes: int) -> None:
    X, y = _blobs(n_classes)
    X_new = np.random.default_rng(1).normal(scale=3.0, size=(40, 2))
    # sklearn minimizes C * sum(loss) + penalty / 2, ours alpha-penalized mean
    # loss, so alpha = 1 / C. Both solvers stop near the optimum, hence the
    # tolerance of 1e-4 (the optimum itself is the same). tol=1e-8 because
    # below about 1e-9 a step lowers the loss by less than float64 rounding,
    # so L-BFGS stops early with a ConvergenceWarning.
    model = OneVsRestClassifier(
        LogisticRegression(alpha=1.0, max_iter=100_000, tol=1e-8)
    )
    reference = SklearnOneVsRest(SklearnLogisticRegression(C=1.0, tol=1e-10))

    model.fit(X, y)
    reference.fit(X, y)

    np.testing.assert_allclose(
        model.decision_function(X_new),
        reference.decision_function(X_new),
        rtol=1e-4,
        atol=1e-4,
    )
    np.testing.assert_array_equal(model.predict(X_new), reference.predict(X_new))


# --- Fitted state and labels --------------------------------------------------


def test_fit_does_not_fit_or_modify_the_given_estimator() -> None:
    base = GaussianNB(var_smoothing=1e-3)

    OneVsRestClassifier(base).fit(*_blobs(3))

    assert not hasattr(base, "theta_")
    assert base.get_params() == GaussianNB(var_smoothing=1e-3).get_params()


def test_fit_stores_the_estimator_unchanged() -> None:
    base = GaussianNB()
    model = OneVsRestClassifier(base)

    model.fit(*_blobs(3))

    assert model.estimator is base
    assert model.get_params() == {"estimator": base}


def test_estimators_are_distinct_objects_with_the_given_hyperparameters() -> None:
    base = GaussianNB(var_smoothing=1e-3)

    model = OneVsRestClassifier(base).fit(*_blobs(4))

    assert len(model.estimators_) == 4
    assert len({id(est) for est in model.estimators_}) == 4
    assert all(est is not base for est in model.estimators_)
    assert all(est.get_params() == base.get_params() for est in model.estimators_)


@pytest.mark.filterwarnings("ignore::mlfs.exceptions.ConvergenceWarning")
def test_default_estimator_is_a_default_logistic_regression() -> None:
    model = OneVsRestClassifier()

    model.fit(*_blobs(3))

    assert model.estimator is None
    assert all(type(est) is LogisticRegression for est in model.estimators_)
    assert model.estimators_[0].get_params() == LogisticRegression().get_params()


def test_each_estimator_is_fitted_on_its_class_against_the_rest() -> None:
    # Class k's estimator sees the positive samples of class k only.
    model = OneVsRestClassifier(GaussianNB()).fit(_X_LINE, _Y_LINE)

    thetas = [est.theta_.tolist() for est in model.estimators_]  # type: ignore[attr-defined]

    # Class a vs rest: positives {-3}, negatives {0, 3} (mean 1.5); and so on.
    assert thetas == [[[1.5], [-3.0]], [[0.0], [0.0]], [[-1.5], [3.0]]]


def test_fit_sets_classes_and_counts() -> None:
    model = OneVsRestClassifier(GaussianNB()).fit(*_blobs(4))

    np.testing.assert_array_equal(model.classes_, [0, 1, 2, 3])
    assert model.n_classes_ == 4
    assert model.n_features_in_ == 2


def test_two_classes_fit_a_single_estimator() -> None:
    model = OneVsRestClassifier(GaussianNB()).fit(*_blobs(2))

    assert len(model.estimators_) == 1
    assert model.n_classes_ == 2


def test_two_classes_output_shapes() -> None:
    X, y = _blobs(2)
    model = OneVsRestClassifier(LogisticRegression(max_iter=10_000)).fit(X, y)

    assert model.decision_function(X).shape == (60,)
    assert model.predict_proba(X).shape == (60, 2)


def test_three_classes_output_shapes() -> None:
    X, y = _blobs(3)
    model = OneVsRestClassifier(LogisticRegression(max_iter=10_000)).fit(X, y)

    assert model.decision_function(X).shape == (90, 3)
    assert model.predict_proba(X).shape == (90, 3)


def test_predict_returns_string_labels() -> None:
    X, y = _blobs(3)
    names = np.array(["cat", "dog", "fox"])[y]

    pred = OneVsRestClassifier(GaussianNB()).fit(X, names).predict(X)

    assert pred.dtype.kind == "U"
    assert set(pred) <= {"cat", "dog", "fox"}
    assert np.mean(pred == names) > 0.8


@pytest.mark.parametrize("labels", [[3, 7, 9], [3, 7]], ids=["three", "two"])
def test_predict_returns_labels_not_indices(labels: list[int]) -> None:
    X, y = _blobs(len(labels))
    y_labels = np.array(labels)[y]

    model = OneVsRestClassifier(GaussianNB()).fit(X, y_labels)

    np.testing.assert_array_equal(model.classes_, labels)
    assert set(model.predict(X)) <= set(labels)
    # Indices 0..K-1 would not be a subset of the labels {3, 7, 9}.
    assert 0 not in set(model.predict(X))


# --- Properties ---------------------------------------------------------------


@given(x=st.lists(st.floats(-50, 50), min_size=1, max_size=10))
def test_predict_proba_rows_are_distributions(x: list[float]) -> None:
    model = OneVsRestClassifier(_ProbaOnly()).fit(_X_LINE, _Y_LINE)

    proba = model.predict_proba(np.array(x).reshape(-1, 1))

    assert np.all(proba >= 0)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-12)


def _exactly(message: str) -> str:
    """Return a ``match`` pattern that requires the whole message to be equal."""
    return f"^{re.escape(message)}$"


# --- Errors and edge cases ------------------------------------------------------


def test_fit_with_a_regressor_raises_value_error() -> None:
    model = OneVsRestClassifier(LinearRegression())  # type: ignore[arg-type]

    with pytest.raises(
        ValueError,
        match=_exactly(
            "estimator must be a classifier (a BaseClassifier), got LinearRegression."
        ),
    ):
        model.fit(*_blobs(3))


def test_fit_with_an_estimator_that_cannot_score_raises_value_error() -> None:
    model = OneVsRestClassifier(_PredictOnly())

    with pytest.raises(
        ValueError,
        match=_exactly(
            "_PredictOnly has neither decision_function nor predict_proba, so its "
            "confidence in a class cannot be compared with the other classes. Use "
            "another base estimator."
        ),
    ):
        model.fit(_X_LINE, _Y_LINE)


def test_fit_with_a_single_class_raises_value_error() -> None:
    with pytest.raises(ValueError, match="at least 2 distinct labels"):
        OneVsRestClassifier(GaussianNB()).fit([[0.0], [1.0]], [5, 5])


def test_fit_with_nan_in_features_raises_value_error() -> None:
    with pytest.raises(ValueError, match="NaN or infinite"):
        OneVsRestClassifier(GaussianNB()).fit([[0.0], [np.nan], [1.0]], [0, 1, 2])


def test_fit_with_nan_in_labels_raises_value_error() -> None:
    with pytest.raises(ValueError, match="y contains NaN"):
        OneVsRestClassifier(GaussianNB()).fit([[0.0], [1.0], [2.0]], [0.0, np.nan, 1.0])


def test_fit_with_mismatched_lengths_raises_value_error() -> None:
    with pytest.raises(ValueError, match="inconsistent numbers of samples"):
        OneVsRestClassifier(GaussianNB()).fit([[0.0], [1.0]], [0, 1, 2])


@pytest.mark.parametrize("method", ["predict", "predict_proba", "decision_function"])
def test_methods_before_fit_raise_not_fitted_error(method: str) -> None:
    model = (
        OneVsRestClassifier(_ProbaOnly())
        if method != "decision_function"
        else (OneVsRestClassifier(_DecisionOnly()))
    )

    with pytest.raises(NotFittedError):
        getattr(model, method)([[0.0]])


@pytest.mark.parametrize("method", ["predict", "predict_proba", "decision_function"])
def test_methods_with_wrong_number_of_features_raise_value_error(method: str) -> None:
    model = OneVsRestClassifier(GaussianNB()).fit(*_blobs(3))
    model_scores = OneVsRestClassifier(LogisticRegression(max_iter=10_000)).fit(
        *_blobs(3)
    )

    with pytest.raises(ValueError, match="3 features, but the estimator was fitted"):
        getattr(model_scores if method == "decision_function" else model, method)(
            [[0.0, 0.0, 0.0]]
        )


def test_predict_proba_with_base_lacking_it_raises_attribute_error() -> None:
    # Unfitted and fitted alike, so hasattr tells whether probabilities exist.
    model = OneVsRestClassifier(LogisticRegression())
    unsuitable = OneVsRestClassifier(_DecisionOnly())

    assert hasattr(model, "predict_proba")
    assert not hasattr(unsuitable, "predict_proba")
    with pytest.raises(AttributeError, match="_DecisionOnly has no predict_proba"):
        unsuitable.predict_proba  # noqa: B018


def test_decision_function_with_base_lacking_scores_raises_attribute_error() -> None:
    model = OneVsRestClassifier(_PredictOnly())

    assert not hasattr(model, "decision_function")
    assert not hasattr(model, "predict_proba")


def test_single_feature_and_one_sample_per_class_work() -> None:
    model = OneVsRestClassifier(KNeighborsClassifier(n_neighbors=1))

    pred = model.fit(_X_LINE, _Y_LINE).predict(_X_LINE)

    np.testing.assert_array_equal(pred, _Y_LINE)
