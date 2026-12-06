"""Tests for mlfs.naive_bayes.GaussianNB."""

import math
import re
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from sklearn.naive_bayes import GaussianNB as SklearnGaussianNB

from mlfs._typing import FloatArray
from mlfs.exceptions import NotFittedError
from mlfs.naive_bayes import GaussianNB
from mlfs.naive_bayes._gaussian_nb import _logsumexp
from mlfs.utils.estimator_checks import check_estimator

# --- Contract ---------------------------------------------------------------


@pytest.mark.parametrize(
    "estimator",
    [
        GaussianNB(),
        GaussianNB(var_smoothing=1e-3),
        GaussianNB(var_smoothing=0.0),
    ],
    ids=["defaults", "large-smoothing", "no-smoothing"],
)
def test_gaussian_nb_satisfies_estimator_contract(estimator: GaussianNB) -> None:
    check_estimator(estimator)


def test_gaussian_nb_with_priors_satisfies_estimator_contract() -> None:
    # Most checks use two classes, so the explicit priors have length 2; the
    # three-class check cannot accept them.
    check_estimator(
        GaussianNB(priors=[0.3, 0.7]),
        expected_failed_checks={
            "check_classifier_multiclass": "priors are given for two classes"
        },
    )


# --- Known answers ----------------------------------------------------------

# Class "a" holds -1 and 1 (mean 0, variance 1); class "b" holds 3 and 5
# (mean 4, variance 1). The population variance divides by n_k = 2:
# a: ((-1)^2 + 1^2) / 2 = 1, b: ((-1)^2 + 1^2) / 2 = 1.
_X_KNOWN = [[-1.0], [1.0], [3.0], [5.0]]
_Y_KNOWN = ["a", "a", "b", "b"]


def test_fit_on_two_1d_classes_learns_hand_computed_statistics() -> None:
    model = GaussianNB(var_smoothing=0.0).fit(_X_KNOWN, _Y_KNOWN)

    np.testing.assert_array_equal(model.classes_, ["a", "b"])
    np.testing.assert_array_equal(model.class_count_, [2.0, 2.0])
    np.testing.assert_array_equal(model.class_prior_, [0.5, 0.5])
    np.testing.assert_array_equal(model.theta_, [[0.0], [4.0]])
    np.testing.assert_array_equal(model.var_, [[1.0], [1.0]])
    assert model.epsilon_ == 0.0
    assert model.n_features_in_ == 1


def test_fit_epsilon_is_var_smoothing_times_largest_feature_variance() -> None:
    # All four values: mean 2, deviations -3, -1, 1, 3, so variance
    # (9 + 1 + 1 + 9) / 4 = 5. With var_smoothing=0.1, epsilon is 0.5 and every
    # class variance becomes 1 + 0.5.
    model = GaussianNB(var_smoothing=0.1).fit(_X_KNOWN, _Y_KNOWN)

    assert model.epsilon_ == pytest.approx(0.5, rel=1e-12)
    np.testing.assert_allclose(model.var_, [[1.5], [1.5]], rtol=1e-12)


def test_predict_proba_matches_hand_computed_posterior() -> None:
    # At x = 1 the Gaussian log-densities differ by
    # ((1-4)^2 - (1-0)^2) / 2 = 4, so with equal priors
    # P(a | x) = 1 / (1 + e^-4) and P(b | x) = 1 / (1 + e^4).
    model = GaussianNB(var_smoothing=0.0).fit(_X_KNOWN, _Y_KNOWN)

    proba = model.predict_proba([[1.0]])

    np.testing.assert_allclose(proba, [[0.9820137900379085, 0.0179862099620915]])


def test_predict_proba_equidistant_point_follows_the_priors() -> None:
    # x = 2 is two units from both means, so the likelihoods are equal and the
    # posterior is the prior.
    model = GaussianNB(priors=[0.9, 0.1], var_smoothing=0.0)
    model.fit(_X_KNOWN, _Y_KNOWN)

    proba = model.predict_proba([[2.0]])

    np.testing.assert_allclose(proba, [[0.9, 0.1]], rtol=1e-12)


def test_predict_with_exact_tie_returns_the_first_class() -> None:
    # Both classes have the same two samples, hence identical likelihoods.
    X = [[-1.0], [1.0], [-1.0], [1.0]]

    labels = GaussianNB().fit(X, ["x", "x", "y", "y"]).predict([[0.3], [5.0]])

    np.testing.assert_array_equal(labels, ["x", "x"])


def test_predict_log_proba_far_from_every_class_stays_finite_and_exact() -> None:
    # At x = 1000 with equal variances 1, the log-likelihood gap is
    # ((1000-4)^2 - 1000^2) / 2 = -3992 in favour of class b, so
    # log P(a | x) = -3992 and log P(b | x) = 0. A naive exp would give 0/0.
    model = GaussianNB(var_smoothing=0.0).fit(_X_KNOWN, _Y_KNOWN)

    log_proba = model.predict_log_proba([[1000.0]])
    proba = model.predict_proba([[1000.0]])

    np.testing.assert_allclose(log_proba, [[-3992.0, 0.0]], atol=1e-9)
    np.testing.assert_array_equal(proba, [[0.0, 1.0]])


def test_predict_proba_with_zero_prior_gives_that_class_probability_zero() -> None:
    model = GaussianNB(priors=[0.0, 1.0]).fit(_X_KNOWN, _Y_KNOWN)

    proba = model.predict_proba([[0.0]])

    np.testing.assert_array_equal(proba, [[0.0, 1.0]])


def test_fit_with_one_class_predicts_it_with_probability_one() -> None:
    model = GaussianNB().fit([[1.0], [2.0], [4.0]], [7, 7, 7])

    np.testing.assert_array_equal(model.predict([[100.0]]), [7])
    np.testing.assert_array_equal(model.predict_proba([[100.0]]), [[1.0]])


def test_logsumexp_matches_hand_computed_value_for_huge_negative_inputs() -> None:
    # log(e^-1000 + e^-1000) = -1000 + log 2; the direct formula gives log(0).
    result = _logsumexp(np.array([[-1000.0, -1000.0], [0.0, -np.inf]]))

    np.testing.assert_allclose(result, [-1000.0 + np.log(2.0), 0.0], rtol=1e-12)


# --- Reference: scikit-learn ------------------------------------------------


def _two_class_data() -> tuple[FloatArray, Any]:
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0.0, 1.0, (40, 3)), rng.normal(1.5, 2.0, (60, 3))])
    y = np.array(["neg"] * 40 + ["pos"] * 60)
    return X, y


def _three_class_data() -> tuple[FloatArray, Any]:
    rng = np.random.default_rng(1)
    centers = np.array(
        [[0.0, 0.0, 0.0, 0.0], [2.0, 1.0, -1.0, 0.0], [-1.0, 3.0, 1.0, 2.0]]
    )
    sizes = [30, 50, 20]
    X = np.vstack(
        [
            c + rng.normal(0.0, s, (n, 4))
            for c, s, n in zip(centers, [1.0, 0.5, 2.0], sizes, strict=True)
        ]
    )
    y = np.repeat(np.array(["ant", "bee", "cat"]), sizes)
    return X, y


def _integer_label_data() -> tuple[FloatArray, Any]:
    rng = np.random.default_rng(2)
    X = rng.normal(size=(50, 2)) * [1.0, 100.0]  # very different scales
    y = rng.integers(3, 7, size=50)
    return X, y


def _single_feature_data() -> tuple[FloatArray, Any]:
    rng = np.random.default_rng(3)
    X = rng.normal(size=(30, 1))
    y = (X[:, 0] + 0.5 * rng.normal(size=30) > 0).astype(int)
    return X, y


def _single_sample_class_data() -> tuple[FloatArray, Any]:
    rng = np.random.default_rng(4)
    X = rng.normal(size=(21, 2))
    y = np.array([0] * 10 + [1] * 10 + [2])
    return X, y


def _constant_feature_data() -> tuple[FloatArray, Any]:
    rng = np.random.default_rng(5)
    X = rng.normal(size=(40, 3))
    X[:, 1] = 3.0
    y = np.array(["u", "v"] * 20)
    return X, y


@pytest.mark.parametrize(
    "make_data",
    [
        _two_class_data,
        _three_class_data,
        _integer_label_data,
        _single_feature_data,
        _single_sample_class_data,
        _constant_feature_data,
    ],
    ids=[
        "two-classes-strings",
        "three-classes-strings",
        "int-labels-different-scales",
        "single-feature",
        "class-with-one-sample",
        "constant-feature",
    ],
)
@pytest.mark.parametrize("var_smoothing", [1e-9, 1e-2], ids=["default", "large"])
def test_gaussian_nb_matches_sklearn(make_data: Any, var_smoothing: float) -> None:
    X, y = make_data()
    ours = GaussianNB(var_smoothing=var_smoothing).fit(X, y)
    reference = SklearnGaussianNB(var_smoothing=var_smoothing).fit(X, y)
    rng = np.random.default_rng(10)
    # Queries include points far outside the training data.
    far = X.mean(axis=0) + 5 * rng.normal(size=(20, X.shape[1])) * X.std(axis=0)
    X_query = np.vstack([X, far])

    np.testing.assert_array_equal(ours.classes_, reference.classes_)
    np.testing.assert_allclose(ours.class_count_, reference.class_count_)
    np.testing.assert_allclose(ours.class_prior_, reference.class_prior_)
    np.testing.assert_allclose(ours.theta_, reference.theta_, rtol=1e-10)
    np.testing.assert_allclose(ours.var_, reference.var_, rtol=1e-10)
    np.testing.assert_allclose(ours.epsilon_, reference.epsilon_, rtol=1e-10)
    assert ours.n_features_in_ == reference.n_features_in_
    np.testing.assert_array_equal(ours.predict(X_query), reference.predict(X_query))
    np.testing.assert_allclose(
        ours.predict_proba(X_query),
        reference.predict_proba(X_query),
        rtol=1e-9,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        ours.predict_log_proba(X_query),
        reference.predict_log_proba(X_query),
        rtol=1e-9,
        atol=1e-9,
    )


@pytest.mark.parametrize(
    ("make_data", "priors"),
    [
        (_two_class_data, [0.8, 0.2]),
        (_three_class_data, [0.2, 0.3, 0.5]),
        (_three_class_data, [0.0, 0.5, 0.5]),
    ],
    ids=["two-classes", "three-classes", "zero-prior"],
)
@pytest.mark.filterwarnings("ignore:divide by zero:RuntimeWarning")  # sklearn's log(0)
def test_gaussian_nb_with_priors_matches_sklearn(
    make_data: Any, priors: list[float]
) -> None:
    X, y = make_data()
    ours = GaussianNB(priors=priors).fit(X, y)
    reference = SklearnGaussianNB(priors=priors).fit(X, y)

    np.testing.assert_allclose(ours.class_prior_, reference.class_prior_)
    np.testing.assert_array_equal(ours.predict(X), reference.predict(X))
    np.testing.assert_allclose(
        ours.predict_proba(X), reference.predict_proba(X), rtol=1e-9, atol=1e-12
    )


def test_predict_proba_far_from_data_matches_sklearn() -> None:
    X, y = _three_class_data()
    X_far = np.array([[1e3, -1e3, 1e3, 0.0], [-500.0, 200.0, 0.0, 800.0]])
    ours = GaussianNB().fit(X, y)
    reference = SklearnGaussianNB().fit(X, y)

    np.testing.assert_allclose(
        ours.predict_log_proba(X_far),
        reference.predict_log_proba(X_far),
        rtol=1e-9,
    )
    np.testing.assert_array_equal(ours.predict_proba(X_far).sum(axis=1), [1.0, 1.0])


# --- Properties -------------------------------------------------------------

_X_TRAIN, _Y_TRAIN = _three_class_data()
_MODEL = GaussianNB().fit(_X_TRAIN, _Y_TRAIN)
_FEW_EXAMPLES = settings(max_examples=50)
_queries = hnp.arrays(
    np.float64,
    shape=st.tuples(st.integers(1, 8), st.just(4)),
    elements=st.floats(-1e4, 1e4),
)


@_FEW_EXAMPLES
@given(X=_queries)
def test_predict_proba_rows_are_distributions(X: FloatArray) -> None:
    proba = _MODEL.predict_proba(X)

    assert np.all((proba >= 0.0) & (proba <= 1.0))
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-12)


@_FEW_EXAMPLES
@given(X=_queries)
def test_predict_returns_a_most_probable_class(X: FloatArray) -> None:
    proba = _MODEL.predict_proba(X)
    chosen = np.searchsorted(_MODEL.classes_, _MODEL.predict(X))

    # Comparing probabilities (not indices) tolerates ties created by rounding.
    np.testing.assert_array_equal(proba[np.arange(len(X)), chosen], proba.max(axis=1))


@_FEW_EXAMPLES
@given(order=st.permutations(range(len(_X_TRAIN))))
def test_fit_is_invariant_to_the_order_of_the_training_samples(
    order: list[int],
) -> None:
    shuffled = GaussianNB().fit(_X_TRAIN[order], _Y_TRAIN[order])

    # Means and variances are sums, so the order only changes rounding.
    np.testing.assert_allclose(shuffled.theta_, _MODEL.theta_, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(shuffled.var_, _MODEL.var_, rtol=1e-10)


# --- Errors and edge cases --------------------------------------------------


def _exact(message: str) -> str:
    """Return a ``match=`` pattern that accepts only ``message``, in full."""
    return f"^{re.escape(message)}$"


_ZERO_VARIANCE_MESSAGE = (
    "Some feature has zero variance within a class and var_smoothing is too "
    "small to fix it; use a positive var_smoothing, for example 1e-9."
)


@pytest.mark.parametrize("value", [-1.0, np.nan, np.inf, -np.inf])
def test_fit_with_invalid_var_smoothing_raises_value_error(value: float) -> None:
    with pytest.raises(
        ValueError, match=_exact(f"var_smoothing must be finite and >= 0, got {value}.")
    ):
        GaussianNB(var_smoothing=value).fit(_X_KNOWN, _Y_KNOWN)


def test_fit_with_zero_var_smoothing_is_accepted() -> None:
    GaussianNB(var_smoothing=0.0).fit(_X_KNOWN, _Y_KNOWN)


def test_fit_with_priors_of_wrong_length_raises_value_error() -> None:
    message = (
        "priors must have shape (2,), one probability per class, but got shape (3,)."
    )
    with pytest.raises(ValueError, match=_exact(message)):
        GaussianNB(priors=[0.2, 0.3, 0.5]).fit(_X_KNOWN, _Y_KNOWN)


def test_fit_with_two_dimensional_priors_raises_value_error() -> None:
    message = (
        "priors must have shape (2,), one probability per class, but got shape (1, 2)."
    )
    with pytest.raises(ValueError, match=_exact(message)):
        GaussianNB(priors=[[0.5, 0.5]]).fit(_X_KNOWN, _Y_KNOWN)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_fit_with_non_finite_priors_raises_value_error(bad: float) -> None:
    with pytest.raises(
        ValueError, match=_exact("priors must be finite and non-negative.")
    ):
        GaussianNB(priors=[0.5, bad]).fit(_X_KNOWN, _Y_KNOWN)


def test_fit_with_negative_priors_raises_value_error() -> None:
    with pytest.raises(
        ValueError, match=_exact("priors must be finite and non-negative.")
    ):
        GaussianNB(priors=[1.5, -0.5]).fit(_X_KNOWN, _Y_KNOWN)


@pytest.mark.parametrize("priors", [[0.5, 0.6], [0.2, 0.2]], ids=["above", "below"])
def test_fit_with_priors_not_summing_to_one_raises_value_error(
    priors: list[float],
) -> None:
    message = f"priors must sum to 1, but they sum to {sum(priors)}."
    with pytest.raises(ValueError, match=_exact(message)):
        GaussianNB(priors=priors).fit(_X_KNOWN, _Y_KNOWN)


def test_fit_with_non_numeric_priors_raises_value_error() -> None:
    with pytest.raises(ValueError, match=r"^priors could not be converted to floats: "):
        GaussianNB(priors=["a", "b"]).fit(_X_KNOWN, _Y_KNOWN)


def test_fit_with_priors_summing_to_one_up_to_rounding_is_accepted() -> None:
    model = GaussianNB(priors=[0.1, 0.2, 0.7000000000000001]).fit(
        [[0.0], [1.0], [2.0]], [0, 1, 2]
    )

    assert model.class_prior_.sum() == pytest.approx(1.0)


def test_fit_with_all_constant_data_and_no_smoothing_raises_value_error() -> None:
    with pytest.raises(ValueError, match=_exact(_ZERO_VARIANCE_MESSAGE)):
        GaussianNB(var_smoothing=0.0).fit([[1.0], [1.0]], [0, 1])


def test_fit_with_class_constant_feature_and_no_smoothing_raises_value_error() -> None:
    # Class 0 has x = 5 twice (variance 0) while the data overall varies, so
    # epsilon would be 0 and the density of class 0 degenerate.
    with pytest.raises(ValueError, match=_exact(_ZERO_VARIANCE_MESSAGE)):
        GaussianNB(var_smoothing=0.0).fit([[5.0], [5.0], [1.0], [3.0]], [0, 0, 1, 1])


def test_fit_with_constant_feature_gives_it_variance_epsilon() -> None:
    X, y = _constant_feature_data()

    model = GaussianNB().fit(X, y)

    np.testing.assert_array_equal(model.var_[:, 1], [model.epsilon_, model.epsilon_])
    assert model.epsilon_ > 0.0
    np.testing.assert_allclose(model.theta_[:, 1], [3.0, 3.0])


def test_fit_with_class_of_one_sample_gives_it_variance_epsilon() -> None:
    model = GaussianNB().fit([[0.0], [1.0], [10.0]], [0, 0, 1])

    np.testing.assert_array_equal(model.theta_, [[0.5], [10.0]])
    assert model.var_[1, 0] == model.epsilon_


def test_fit_with_nan_in_float_labels_raises_value_error() -> None:
    with pytest.raises(ValueError, match=_exact("y contains NaN or infinite values.")):
        GaussianNB().fit([[0.0], [1.0]], [0.0, np.nan])


def test_fit_with_two_dimensional_labels_raises_value_error() -> None:
    with pytest.raises(
        ValueError, match=_exact("Expected y to be a 1D array, got shape (2, 1).")
    ):
        GaussianNB().fit([[0.0], [1.0]], [[0], [1]])


def test_predict_before_fit_raises_not_fitted_error() -> None:
    with pytest.raises(NotFittedError):
        GaussianNB().predict([[0.0]])


@pytest.mark.parametrize("method", ["predict", "predict_proba", "predict_log_proba"])
def test_predict_methods_with_wrong_number_of_features_raise_value_error(
    method: str,
) -> None:
    model = GaussianNB().fit(_X_KNOWN, _Y_KNOWN)

    with pytest.raises(
        ValueError,
        match=_exact("X has 2 features, but the estimator was fitted with 1 features."),
    ):
        getattr(model, method)([[0.0, 1.0]])


def test_predict_proba_with_nan_raises_value_error() -> None:
    model = GaussianNB().fit(_X_KNOWN, _Y_KNOWN)

    with pytest.raises(
        ValueError, match=_exact("Input contains NaN or infinite values.")
    ):
        model.predict_proba([[np.nan]])


def test_fit_does_not_alias_the_priors_given_by_the_caller() -> None:
    priors = np.array([0.5, 0.5])

    model = GaussianNB(priors=priors).fit(_X_KNOWN, _Y_KNOWN)
    model.class_prior_[0] = 0.0

    np.testing.assert_array_equal(priors, [0.5, 0.5])


# --- Normalizing constant ---------------------------------------------------


def test_joint_log_likelihood_matches_hand_computed_gaussian_log_density() -> None:
    # The Gaussian normalizing constant -0.5 * log(2 * pi * var) is identical
    # for every class, so it cancels in predict, predict_proba and
    # predict_log_proba. The private method is the only place where it is
    # observable, hence it is tested directly.
    # Class "a": mean 0, variance 1, prior 0.25; class "b": mean 4, variance 1,
    # prior 0.75. At x = 1: (x - mean)^2 / var is 1 for "a" and 9 for "b".
    model = GaussianNB(priors=[0.25, 0.75], var_smoothing=0.0)
    model.fit(_X_KNOWN, _Y_KNOWN)
    log_2pi = math.log(2 * math.pi)

    jll = model._joint_log_likelihood([[1.0]])

    expected = [
        [
            math.log(0.25) - 0.5 * (log_2pi + 1.0),
            math.log(0.75) - 0.5 * (log_2pi + 9.0),
        ]
    ]
    np.testing.assert_allclose(jll, expected, rtol=1e-12)


def test_joint_log_likelihood_with_variance_four_scales_the_constant() -> None:
    # One class with samples 0 and 4: mean 2, variance (4 + 4) / 2 = 4. At
    # x = 4: -0.5 * (log(2 * pi * 4) + (4 - 2)^2 / 4) with prior 1.
    model = GaussianNB(var_smoothing=0.0).fit([[0.0], [4.0]], [0, 0])

    jll = model._joint_log_likelihood([[4.0]])

    expected = -0.5 * (math.log(2 * math.pi * 4.0) + 1.0)
    np.testing.assert_allclose(jll, [[expected]], rtol=1e-12)
