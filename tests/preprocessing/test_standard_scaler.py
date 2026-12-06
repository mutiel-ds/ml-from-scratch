"""Tests for mlfs.preprocessing.StandardScaler."""

import warnings

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from sklearn import preprocessing as sk_preprocessing

from mlfs._typing import FloatArray
from mlfs.exceptions import NotFittedError
from mlfs.preprocessing import StandardScaler
from mlfs.utils.estimator_checks import check_estimator

FLAGS = [(True, True), (True, False), (False, True), (False, False)]
FLAG_IDS = ["mean+std", "mean-only", "std-only", "identity"]


def _fitted(stat: FloatArray | None) -> FloatArray:
    """Narrow an attribute that must exist for the flags under test."""
    assert stat is not None
    return stat


def _data(seed: int, n_samples: int = 40, n_features: int = 4) -> FloatArray:
    """Features with different means and spreads."""
    rng = np.random.default_rng(seed)
    scales = np.array([0.01, 1.0, 50.0, 1e3])[:n_features]
    data: FloatArray = rng.normal(size=(n_samples, n_features)) * scales + 7.0
    return data


# --- Contract ---------------------------------------------------------------


@pytest.mark.parametrize(
    "estimator",
    [StandardScaler(with_mean=m, with_std=s) for m, s in FLAGS],
    ids=FLAG_IDS,
)
def test_standard_scaler_satisfies_estimator_contract(
    estimator: StandardScaler,
) -> None:
    check_estimator(estimator)


# --- Known answers ----------------------------------------------------------


def test_standard_scaler_column_1_2_3_has_known_statistics() -> None:
    # Mean 2; squared deviations 1, 0, 1 so population variance 2/3;
    # z-scores are -1/sqrt(2/3) = -sqrt(3/2), 0, +sqrt(3/2).
    scaler = StandardScaler().fit([[1.0], [2.0], [3.0]])

    np.testing.assert_allclose(_fitted(scaler.mean_), [2.0])
    np.testing.assert_allclose(_fitted(scaler.var_), [2 / 3])
    np.testing.assert_allclose(_fitted(scaler.scale_), [np.sqrt(2 / 3)])
    np.testing.assert_allclose(
        scaler.transform([[1.0], [2.0], [3.0]]),
        [[-np.sqrt(1.5)], [0.0], [np.sqrt(1.5)]],
    )
    assert scaler.n_samples_seen_ == 3
    assert scaler.n_features_in_ == 1


def test_standard_scaler_two_points_become_minus_one_and_plus_one() -> None:
    # Mean 5, deviations -2 and +2, variance 4, standard deviation 2.
    Z = StandardScaler().fit_transform([[3.0], [7.0]])

    np.testing.assert_allclose(Z, [[-1.0], [1.0]])


def test_standard_scaler_features_are_scaled_independently() -> None:
    # Column 0 is [0, 10] (mean 5, std 5); column 1 is [0, 2] (mean 1, std 1).
    Z = StandardScaler().fit_transform([[0.0, 0.0], [10.0, 2.0]])

    np.testing.assert_allclose(Z, [[-1.0, -1.0], [1.0, 1.0]])


def test_standard_scaler_constant_column_is_centered_with_scale_one() -> None:
    scaler = StandardScaler().fit([[4.0, 1.0], [4.0, 3.0]])

    np.testing.assert_allclose(_fitted(scaler.scale_), [1.0, 1.0])
    np.testing.assert_allclose(_fitted(scaler.var_), [0.0, 1.0])
    np.testing.assert_allclose(
        scaler.transform([[4.0, 2.0], [5.0, 2.0]]), [[0.0, 0.0], [1.0, 0.0]]
    )


def test_standard_scaler_transforms_new_data_with_training_statistics() -> None:
    scaler = StandardScaler().fit([[0.0], [10.0]])  # mean 5, std 5

    np.testing.assert_allclose(scaler.transform([[20.0]]), [[3.0]])
    np.testing.assert_allclose(scaler.inverse_transform([[3.0]]), [[20.0]])


def test_standard_scaler_with_mean_only_subtracts_the_mean() -> None:
    scaler = StandardScaler(with_std=False).fit([[1.0], [5.0]])

    np.testing.assert_allclose(scaler.transform([[1.0], [5.0]]), [[-2.0], [2.0]])


def test_standard_scaler_with_std_only_divides_without_centering() -> None:
    # Standard deviation of [3, 7] is 2.
    scaler = StandardScaler(with_mean=False).fit([[3.0], [7.0]])

    np.testing.assert_allclose(scaler.transform([[3.0], [7.0]]), [[1.5], [3.5]])


def test_standard_scaler_with_both_flags_off_is_the_identity() -> None:
    X = [[1.0, 2.0], [3.0, 4.0]]

    Z = StandardScaler(with_mean=False, with_std=False).fit_transform(X)

    np.testing.assert_array_equal(Z, X)


@pytest.mark.parametrize(
    ("with_mean", "with_std", "has_mean", "has_stats"),
    [
        (True, True, True, True),
        (True, False, True, False),
        (False, True, True, True),
        (False, False, False, False),
    ],
    ids=FLAG_IDS,
)
def test_standard_scaler_stores_attributes_that_depend_on_the_flags(
    with_mean: bool, with_std: bool, has_mean: bool, has_stats: bool
) -> None:
    scaler = StandardScaler(with_mean=with_mean, with_std=with_std)

    scaler.fit([[1.0, 2.0], [3.0, 2.0]])

    assert (scaler.mean_ is not None) == has_mean
    assert (scaler.var_ is not None) == has_stats
    assert (scaler.scale_ is not None) == has_stats
    assert scaler.n_samples_seen_ == 2
    assert scaler.n_features_in_ == 2


# --- Reference: scikit-learn ------------------------------------------------


@pytest.mark.parametrize(("with_mean", "with_std"), FLAGS, ids=FLAG_IDS)
def test_standard_scaler_matches_scikit_learn(with_mean: bool, with_std: bool) -> None:
    X = _data(seed=0)
    X_new = _data(seed=1, n_samples=7)
    ours = StandardScaler(with_mean=with_mean, with_std=with_std).fit(X)
    ref = sk_preprocessing.StandardScaler(with_mean=with_mean, with_std=with_std).fit(X)

    # Closed-form statistics, only summation order differs: rtol 1e-10.
    for name in ("mean_", "var_", "scale_"):
        expected = getattr(ref, name)
        actual = getattr(ours, name)
        if expected is None:
            assert actual is None
        else:
            np.testing.assert_allclose(actual, expected, rtol=1e-10)
    assert ours.n_samples_seen_ == ref.n_samples_seen_
    np.testing.assert_allclose(ours.transform(X_new), ref.transform(X_new), rtol=1e-10)
    Z = ref.transform(X_new)
    np.testing.assert_allclose(
        ours.inverse_transform(Z), ref.inverse_transform(Z), rtol=1e-10
    )


def test_standard_scaler_matches_scikit_learn_on_constant_and_offset_columns() -> None:
    # 0.1 repeated has a rounding error in its mean; 1e8 has a large offset.
    X = np.column_stack(
        [np.full(5, 0.1), np.full(5, 1e8), 1e8 + np.arange(5.0), np.arange(5.0)]
    )
    ours = StandardScaler().fit(X)
    ref = sk_preprocessing.StandardScaler().fit(X)

    np.testing.assert_allclose(_fitted(ours.scale_), ref.scale_, rtol=1e-10)
    np.testing.assert_allclose(ours.transform(X), ref.transform(X), atol=1e-9)


# --- Properties -------------------------------------------------------------

# Nonzero magnitudes stay above 1e-100: below about 1e-154 the variance (a
# square) underflows into subnormal floats with only a few significant bits,
# and no scaler can then standardize exactly (scikit-learn gives the same
# inexact values, for example +/-0.922 for the column [5.8e-162, 0]).
_matrices = hnp.arrays(
    dtype=np.float64,
    shape=hnp.array_shapes(min_dims=2, max_dims=2, min_side=2, max_side=12),
    elements=st.one_of(st.just(0.0), st.floats(1e-100, 1e6), st.floats(-1e6, -1e-100)),
)


@given(X=_matrices)
def test_standard_scaler_output_has_zero_mean_and_unit_or_zero_std(
    X: FloatArray,
) -> None:
    Z = StandardScaler().fit_transform(X)

    # Spread can be below rounding noise for nearly constant columns; compare
    # with an absolute tolerance scaled to the data, 1e-6 being generous.
    np.testing.assert_allclose(Z.mean(axis=0), 0.0, atol=1e-6)
    std = Z.std(axis=0)
    is_unit = np.isclose(std, 1.0, rtol=1e-6)
    is_zero = np.isclose(std, 0.0, atol=1e-6)
    assert np.all(is_unit | is_zero)


@given(X=_matrices, with_mean=st.booleans(), with_std=st.booleans())
def test_standard_scaler_inverse_transform_undoes_transform(
    X: FloatArray, with_mean: bool, with_std: bool
) -> None:
    scaler = StandardScaler(with_mean=with_mean, with_std=with_std).fit(X)

    X_back = scaler.inverse_transform(scaler.transform(X))

    np.testing.assert_allclose(X_back, X, rtol=1e-9, atol=1e-6)


@given(
    value=st.floats(-1e6, 1e6),
    shape=st.tuples(st.integers(1, 10), st.integers(1, 4)),
)
def test_standard_scaler_constant_columns_become_zero_without_warnings(
    value: float, shape: tuple[int, int]
) -> None:
    X = np.full(shape, value)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Z = StandardScaler().fit_transform(X)

    # The computed mean may be off by one rounding error, which scale 1 keeps.
    np.testing.assert_allclose(Z, 0.0, atol=1e-9)


@given(offset=st.floats(1e6, 1e9))
def test_standard_scaler_large_offset_keeps_accuracy(offset: float) -> None:
    # Spread is exactly 1 around the offset: values offset +/- 1 give std 1.
    X = np.array([[offset - 1.0], [offset + 1.0], [offset - 1.0], [offset + 1.0]])

    Z = StandardScaler().fit_transform(X)

    # float64 spacing near 1e9 is about 1e-7, so errors of ~1e-7 are expected.
    np.testing.assert_allclose(Z, [[-1.0], [1.0], [-1.0], [1.0]], atol=1e-6)


# --- Errors and edge cases --------------------------------------------------


@pytest.mark.parametrize("flag", ["with_mean", "with_std"])
@pytest.mark.parametrize("bad", [1, 0, "yes", None], ids=["one", "zero", "str", "none"])
def test_standard_scaler_fit_with_non_bool_flag_raises_value_error(
    flag: str, bad: object
) -> None:
    scaler = StandardScaler(**{flag: bad})  # type: ignore[arg-type]

    with pytest.raises(ValueError, match=f"{flag} must be a bool"):
        scaler.fit([[1.0], [2.0]])


def test_standard_scaler_accepts_numpy_bool_flags() -> None:
    scaler = StandardScaler(
        with_mean=np.bool_(False),  # type: ignore[arg-type]
        with_std=np.bool_(True),  # type: ignore[arg-type]
    )

    scaler.fit([[1.0], [3.0]])

    np.testing.assert_allclose(scaler.transform([[1.0]]), [[1.0]])


def test_standard_scaler_init_stores_hyperparameters_unchanged() -> None:
    scaler = StandardScaler(with_mean=False, with_std=True)

    assert scaler.get_params() == {"with_mean": False, "with_std": True}


def test_standard_scaler_single_sample_has_scale_one_and_gives_zeros() -> None:
    scaler = StandardScaler().fit([[3.0, -2.0]])

    np.testing.assert_allclose(_fitted(scaler.scale_), [1.0, 1.0])
    np.testing.assert_allclose(scaler.transform([[3.0, -2.0]]), [[0.0, 0.0]])
    assert scaler.n_samples_seen_ == 1


def test_standard_scaler_single_feature_works() -> None:
    Z = StandardScaler().fit_transform([[1.0], [3.0]])

    np.testing.assert_allclose(Z, [[-1.0], [1.0]])


def test_standard_scaler_nearly_constant_column_is_not_blown_up() -> None:
    # Variance 1e-34 is rounding noise next to a mean of 0.1: scale stays 1.
    scaler = StandardScaler().fit([[0.1], [0.1], [0.1]])

    np.testing.assert_allclose(_fitted(scaler.scale_), [1.0])


def test_standard_scaler_tiny_but_real_spread_is_scaled() -> None:
    # Spread 1e-6 around a mean of 0 is real signal, far above rounding error.
    Z = StandardScaler().fit_transform([[-1e-6], [1e-6]])

    np.testing.assert_allclose(Z, [[-1.0], [1.0]])


@pytest.mark.parametrize("method", ["transform", "inverse_transform"])
def test_standard_scaler_wrong_number_of_features_raises_value_error(
    method: str,
) -> None:
    scaler = StandardScaler().fit([[1.0, 2.0], [3.0, 4.0]])

    with pytest.raises(ValueError, match="X has 3 features"):
        getattr(scaler, method)([[1.0, 2.0, 3.0]])


@pytest.mark.parametrize("method", ["transform", "inverse_transform"])
def test_standard_scaler_before_fit_raises_not_fitted_error(method: str) -> None:
    with pytest.raises(NotFittedError):
        getattr(StandardScaler(), method)([[1.0]])


@pytest.mark.parametrize("bad", [np.nan, np.inf], ids=["nan", "inf"])
def test_standard_scaler_fit_with_non_finite_input_raises_value_error(
    bad: float,
) -> None:
    with pytest.raises(ValueError, match="NaN or infinite"):
        StandardScaler().fit([[1.0], [bad]])


@pytest.mark.parametrize("method", ["transform", "inverse_transform"])
def test_standard_scaler_nan_in_new_data_raises_value_error(method: str) -> None:
    scaler = StandardScaler().fit([[1.0], [2.0]])

    with pytest.raises(ValueError, match="NaN or infinite"):
        getattr(scaler, method)([[np.nan]])


@pytest.mark.parametrize(("with_mean", "with_std"), FLAGS, ids=FLAG_IDS)
def test_standard_scaler_does_not_modify_the_inputs(
    with_mean: bool, with_std: bool
) -> None:
    X = _data(seed=3)
    original = X.copy()
    scaler = StandardScaler(with_mean=with_mean, with_std=with_std).fit(X)

    Z = scaler.transform(X)
    Z_copy = Z.copy()
    scaler.inverse_transform(Z)

    np.testing.assert_array_equal(X, original)
    np.testing.assert_array_equal(Z, Z_copy)


def test_standard_scaler_fit_after_refit_forgets_previous_flags() -> None:
    scaler = StandardScaler().fit([[1.0], [3.0]])

    scaler.set_params(with_mean=False, with_std=False).fit([[1.0], [3.0]])

    assert scaler.mean_ is None
    np.testing.assert_allclose(scaler.transform([[5.0]]), [[5.0]])
