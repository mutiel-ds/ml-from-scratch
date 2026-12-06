"""Tests for mlfs.decomposition.PCA."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from sklearn import decomposition as sk_decomposition

from mlfs._typing import FloatArray
from mlfs.decomposition import PCA
from mlfs.exceptions import NotFittedError
from mlfs.utils.estimator_checks import check_estimator


def _data(seed: int, n_samples: int = 40, n_features: int = 5) -> FloatArray:
    """Correlated, anisotropic data with a non-zero mean."""
    rng = np.random.default_rng(seed)
    mixing = rng.normal(size=(n_features, n_features))
    return rng.normal(size=(n_samples, n_features)) @ mixing + 3.0


# --- Contract ---------------------------------------------------------------


@pytest.mark.parametrize(
    "estimator",
    [
        PCA(),
        PCA(n_components=2),
        PCA(n_components=0.9),
        PCA(whiten=True),
    ],
    ids=["defaults", "int-components", "float-components", "whiten"],
)
def test_pca_satisfies_estimator_contract(estimator: PCA) -> None:
    check_estimator(estimator)


# --- Known answers ----------------------------------------------------------


def test_pca_points_on_a_line_have_one_component_with_all_variance() -> None:
    # Points (1,2), (2,4), (3,6): mean (2,4); centered (-1,-2), (0,0), (1,2).
    # Covariance = [[1, 2], [2, 4]] with eigenvalues 5 and 0, and the top
    # eigenvector is (1, 2) / sqrt(5).
    X = [[1, 2], [2, 4], [3, 6]]

    pca = PCA().fit(X)

    np.testing.assert_allclose(pca.mean_, [2, 4])
    np.testing.assert_allclose(pca.components_[0], np.array([1, 2]) / np.sqrt(5))
    np.testing.assert_allclose(pca.explained_variance_, [5, 0], atol=1e-12)
    np.testing.assert_allclose(pca.explained_variance_ratio_, [1, 0], atol=1e-12)
    # Singular value: sigma^2 = lambda * (n - 1) = 10.
    np.testing.assert_allclose(pca.singular_values_[0], np.sqrt(10))
    np.testing.assert_allclose(pca.transform(X)[:, 0], [-np.sqrt(5), 0, np.sqrt(5)])


def test_pca_diagonal_scaled_data_has_the_axes_as_components() -> None:
    # Centered points (+-2, 0) and (0, +-1): covariance = diag(8/3, 2/3),
    # so the components are the coordinate axes, the larger variance first.
    X = [[2, 0], [-2, 0], [0, 1], [0, -1]]

    pca = PCA().fit(X)

    np.testing.assert_allclose(pca.components_, [[1, 0], [0, 1]], atol=1e-12)
    np.testing.assert_allclose(pca.explained_variance_, [8 / 3, 2 / 3])
    np.testing.assert_allclose(pca.explained_variance_ratio_, [0.8, 0.2])


def test_pca_whiten_on_diagonal_data_divides_by_standard_deviation() -> None:
    X = np.array([[2, 0], [-2, 0], [0, 1], [0, -1]])

    Z = PCA(whiten=True).fit_transform(X)

    # Unwhitened scores are the coordinates themselves, with std sqrt(8/3) and
    # sqrt(2/3).
    np.testing.assert_allclose(Z[0], [2 / np.sqrt(8 / 3), 0], atol=1e-12)
    np.testing.assert_allclose(Z[2], [0, 1 / np.sqrt(2 / 3)], atol=1e-12)


def test_pca_noise_variance_is_mean_of_discarded_eigenvalues() -> None:
    # Eigenvalues 8/3 and 2/3 (see the diagonal case); keeping one leaves 2/3.
    X = [[2, 0], [-2, 0], [0, 1], [0, -1]]

    pca = PCA(n_components=1).fit(X)

    assert pca.noise_variance_ == pytest.approx(2 / 3)


def test_pca_noise_variance_is_zero_when_nothing_is_discarded() -> None:
    pca = PCA().fit(_data(0))

    assert pca.noise_variance_ == 0.0


@pytest.mark.parametrize(
    ("n_components", "expected"),
    [(0.5, 1), (0.79, 1), (0.81, 2), (0.99, 2)],
)
def test_pca_float_n_components_picks_smallest_count_above_threshold(
    n_components: float, expected: int
) -> None:
    # Ratios are exactly [0.8, 0.2], so the cumulative sums are [0.8, 1.0].
    X = [[2, 0], [-2, 0], [0, 1], [0, -1]]

    pca = PCA(n_components=n_components).fit(X)

    assert pca.n_components_ == expected


def test_pca_sign_convention_makes_largest_entry_of_each_axis_positive() -> None:
    pca = PCA().fit(_data(1))

    largest = pca.components_[
        np.arange(pca.n_components_), np.argmax(np.abs(pca.components_), axis=1)
    ]
    assert np.all(largest > 0)


# --- Reference: scikit-learn ------------------------------------------------


@pytest.mark.parametrize(
    "shape",
    [(40, 5), (8, 20), (20, 1), (6, 6)],
    ids=["tall", "wide", "one-feature", "square"],
)
@pytest.mark.parametrize(
    ("n_components", "whiten"),
    [(None, False), (2, False), (0.9, False), (None, True), (3, True)],
    ids=["all", "int", "float", "all-whiten", "int-whiten"],
)
def test_pca_matches_scikit_learn(
    shape: tuple[int, int], n_components: int | float | None, whiten: bool
) -> None:
    X = _data(2, *shape)
    if isinstance(n_components, int):
        n_components = min(n_components, *shape)
    ours = PCA(n_components=n_components, whiten=whiten).fit(X)
    ref = sk_decomposition.PCA(
        n_components=n_components, whiten=whiten, svd_solver="full"
    )
    ref.fit(X)

    # Centered data has rank at most n_samples - 1, so the last axis of a wide
    # or square matrix spans the null space: any unit vector is valid there and
    # the two LAPACK paths may pick different ones. Compare only the axes with
    # variance. Both sides use the same SVD and sign rule, so signs agree
    # exactly; atol covers variances that are numerically zero.
    rank = min(shape[0] - 1, shape[1], ours.n_components_)
    np.testing.assert_allclose(
        ours.components_[:rank], ref.components_[:rank], rtol=1e-7, atol=1e-10
    )
    for name in (
        "explained_variance_",
        "explained_variance_ratio_",
        "singular_values_",
        "mean_",
    ):
        np.testing.assert_allclose(
            getattr(ours, name), getattr(ref, name), rtol=1e-7, atol=1e-10, err_msg=name
        )
    assert ours.n_components_ == ref.n_components_
    assert ours.noise_variance_ == pytest.approx(ref.noise_variance_, abs=1e-10)
    assert ours.n_samples_ == ref.n_samples_
    assert ours.n_features_in_ == ref.n_features_in_
    Z_ref = ref.transform(X)
    np.testing.assert_allclose(
        ours.transform(X)[:, :rank], Z_ref[:, :rank], rtol=1e-7, atol=1e-9
    )
    # Round trip on the informative axes only, for the same reason.
    Z_info = Z_ref.copy()
    Z_info[:, rank:] = 0
    np.testing.assert_allclose(
        ours.inverse_transform(Z_info),
        ref.inverse_transform(Z_info),
        rtol=1e-7,
        atol=1e-9,
    )


# --- Properties -------------------------------------------------------------

_matrices = hnp.arrays(
    dtype=np.float64,
    shape=st.tuples(st.integers(3, 12), st.integers(1, 6)),
    elements=st.floats(-100, 100),
)


@given(X=_matrices)
def test_pca_components_are_orthonormal(X: FloatArray) -> None:
    pca = PCA().fit(X)

    gram = pca.components_ @ pca.components_.T
    np.testing.assert_allclose(gram, np.eye(pca.n_components_), atol=1e-8)


@given(X=_matrices)
def test_pca_keeping_all_components_reconstructs_exactly(X: FloatArray) -> None:
    pca = PCA().fit(X)

    X_back = pca.inverse_transform(pca.transform(X))

    # Floating point: error scales with the magnitude of the data.
    np.testing.assert_allclose(X_back, X, atol=1e-7)


@given(X=_matrices, whiten=st.booleans())
def test_pca_inverse_transform_undoes_transform_with_and_without_whiten(
    X: FloatArray, whiten: bool
) -> None:
    pca = PCA(whiten=whiten).fit(X)

    X_back = pca.inverse_transform(pca.transform(X))

    np.testing.assert_allclose(X_back, X, atol=1e-6)


@given(X=_matrices)
def test_pca_explained_variance_ratios_sum_to_one_and_decrease(X: FloatArray) -> None:
    pca = PCA().fit(X)

    ratio = pca.explained_variance_ratio_
    # Constant data has no variance to explain: all zeros by convention.
    expected_sum = 1.0 if pca.explained_variance_.sum() > 0 else 0.0
    assert ratio.sum() == pytest.approx(expected_sum)
    assert np.all(np.diff(ratio) <= 1e-12)


def test_pca_whitened_output_has_unit_variance_and_identity_covariance() -> None:
    X = _data(3)

    Z = PCA(whiten=True).fit_transform(X)

    np.testing.assert_allclose(Z.mean(axis=0), 0, atol=1e-10)
    np.testing.assert_allclose(np.cov(Z, rowvar=False), np.eye(5), atol=1e-10)


def test_pca_unwhitened_scores_are_uncorrelated_with_component_variances() -> None:
    X = _data(4)

    pca = PCA().fit(X)
    cov = np.cov(pca.transform(X), rowvar=False)

    np.testing.assert_allclose(cov, np.diag(pca.explained_variance_), atol=1e-9)


def test_pca_reconstruction_error_never_increases_with_more_components() -> None:
    X = _data(5)
    errors = []
    for k in range(1, 6):
        pca = PCA(n_components=k).fit(X)
        errors.append(np.sum((pca.inverse_transform(pca.transform(X)) - X) ** 2))

    assert np.all(np.diff(errors) <= 1e-9)
    # Eckart-Young: the squared error equals the sum of the discarded squared
    # singular values.
    full = PCA().fit(X)
    np.testing.assert_allclose(errors[0], np.sum(full.singular_values_[1:] ** 2))


def test_pca_fit_transform_equals_fit_then_transform() -> None:
    X = _data(6)

    combined = PCA(n_components=2).fit_transform(X)
    separate = PCA(n_components=2).fit(X).transform(X)

    np.testing.assert_array_equal(combined, separate)


# --- Edge cases -------------------------------------------------------------


def test_pca_single_feature_keeps_one_component_with_all_variance() -> None:
    # Values 1, 2, 3: variance 1, component is the single axis.
    pca = PCA().fit([[1], [2], [3]])

    np.testing.assert_allclose(pca.components_, [[1.0]])
    np.testing.assert_allclose(pca.explained_variance_, [1.0])
    np.testing.assert_allclose(pca.explained_variance_ratio_, [1.0])


def test_pca_two_samples_give_one_informative_component() -> None:
    # Centered points are (-1, -1) and (1, 1): one axis (1, 1)/sqrt(2).
    pca = PCA().fit([[0, 0], [2, 2]])

    assert pca.n_components_ == 2
    np.testing.assert_allclose(pca.components_[0], [1 / np.sqrt(2)] * 2)
    # Both centered points have squared norm 2, so the total is 4 and the
    # variance divides by n - 1 = 1.
    np.testing.assert_allclose(pca.explained_variance_, [4, 0], atol=1e-12)


def test_pca_fewer_samples_than_features_keeps_at_most_n_samples_components() -> None:
    pca = PCA().fit(_data(7, n_samples=4, n_features=10))

    assert pca.n_components_ == 4
    assert pca.components_.shape == (4, 10)


def test_pca_float_threshold_needing_every_component_keeps_all() -> None:
    # Equal variance on both axes: ratios [0.5, 0.5], so 0.99 needs both.
    X = [[1, 0], [-1, 0], [0, 1], [0, -1]]

    pca = PCA(n_components=0.99).fit(X)

    assert pca.n_components_ == 2


def test_pca_float_threshold_above_the_total_rounding_is_capped() -> None:
    # The largest float below 1 can exceed the (rounded) cumulative sum of
    # all ratios; the component count must still not exceed the maximum.
    pca = PCA(n_components=np.nextafter(1.0, 0.0)).fit(_data(8, 6, 3))

    assert pca.n_components_ <= 3


def test_pca_constant_data_has_zero_variance_and_zero_ratios() -> None:
    X = np.full((5, 3), 2.5)

    pca = PCA().fit(X)

    np.testing.assert_allclose(pca.explained_variance_, 0)
    np.testing.assert_array_equal(pca.explained_variance_ratio_, 0)
    np.testing.assert_allclose(pca.mean_, 2.5)


def test_pca_whiten_leaves_zero_variance_components_finite() -> None:
    # Points on a line: the second component has zero variance.
    X = np.array([[1, 2], [2, 4], [3, 6]])

    Z = PCA(whiten=True).fit_transform(X)

    assert np.all(np.isfinite(Z))
    np.testing.assert_allclose(Z[:, 0].std(ddof=1), 1.0)


def test_pca_accepts_numpy_integer_n_components() -> None:
    pca = PCA(n_components=np.int64(2)).fit(_data(9))  # type: ignore[arg-type]

    assert pca.n_components_ == 2


def test_pca_accepts_numpy_float_n_components() -> None:
    pca = PCA(n_components=np.float64(0.5)).fit(_data(9))

    assert 1 <= pca.n_components_ <= 5


def test_pca_refit_replaces_the_previous_fit() -> None:
    pca = PCA(n_components=1).fit(_data(10, n_features=4))

    pca.fit(_data(11, n_features=2))

    assert pca.n_features_in_ == 2
    assert pca.components_.shape == (1, 2)


def test_pca_fit_does_not_modify_input() -> None:
    X = _data(12)
    X_before = X.copy()

    PCA(whiten=True).fit(X)

    np.testing.assert_array_equal(X, X_before)


# --- Errors -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("n_components", "message"),
    [
        (0, r"n_components must be >= 1"),
        (-2, r"n_components must be >= 1"),
        (6, r"n_components=6 must be <= min\(n_samples, n_features\)=5"),
        (True, r"must not be a bool"),
        (np.bool_(False), r"must not be a bool"),
        (0.0, r"open interval \(0, 1\)"),
        (1.0, r"open interval \(0, 1\)"),
        (1.5, r"open interval \(0, 1\)"),
        (-0.5, r"open interval \(0, 1\)"),
        (float("nan"), r"open interval \(0, 1\)"),
        (float("inf"), r"open interval \(0, 1\)"),
        ("mle", r"None, an int or a float"),
    ],
    ids=[
        "zero",
        "negative",
        "too-large",
        "true",
        "numpy-bool",
        "float-zero",
        "float-one",
        "float-above-one",
        "float-negative",
        "nan",
        "inf",
        "string",
    ],
)
def test_pca_fit_with_invalid_n_components_raises_value_error(
    n_components: object, message: str
) -> None:
    X = _data(13, n_samples=10, n_features=5)

    with pytest.raises(ValueError, match=message):
        PCA(n_components=n_components).fit(X)  # type: ignore[arg-type]


@pytest.mark.parametrize("whiten", [1, "yes", None])
def test_pca_fit_with_non_bool_whiten_raises_value_error(whiten: object) -> None:
    with pytest.raises(ValueError, match="whiten must be a bool"):
        PCA(whiten=whiten).fit(_data(14))  # type: ignore[arg-type]


def test_pca_fit_with_a_single_sample_raises_value_error() -> None:
    with pytest.raises(ValueError, match="at least 2 samples"):
        PCA().fit([[1.0, 2.0, 3.0]])


def test_pca_fit_with_nan_raises_value_error() -> None:
    with pytest.raises(ValueError, match="NaN or infinite"):
        PCA().fit([[1.0, np.nan], [2.0, 3.0]])


def test_pca_transform_before_fit_raises_not_fitted_error() -> None:
    with pytest.raises(NotFittedError):
        PCA().transform([[1.0, 2.0]])


def test_pca_inverse_transform_before_fit_raises_not_fitted_error() -> None:
    with pytest.raises(NotFittedError):
        PCA().inverse_transform([[1.0]])


def test_pca_transform_with_wrong_feature_count_raises_value_error() -> None:
    pca = PCA().fit(_data(15))

    with pytest.raises(ValueError, match="X has 2 features"):
        pca.transform(np.ones((3, 2)))


def test_pca_inverse_transform_with_wrong_column_count_raises_value_error() -> None:
    pca = PCA(n_components=2).fit(_data(16))

    with pytest.raises(ValueError, match="X has 3 columns, but the estimator keeps 2"):
        pca.inverse_transform(np.ones((4, 3)))


# --- Mutation-testing additions ---------------------------------------------


def test_pca_whiten_does_not_rescale_a_zero_variance_component() -> None:
    # Training points on y = 2x: mean (2, 4), axes (1, 2)/sqrt(5) with variance
    # 5 and (2, -1)/sqrt(5) with variance 0. The new point (3, 4) is off the
    # line; centered it is (1, 0), so its scores are 1/sqrt(5) and 2/sqrt(5).
    # The variance-5 axis is divided by sqrt(5); the zero-variance one must be
    # left alone (scale 1), not divided by anything else.
    pca = PCA(whiten=True).fit([[1, 2], [2, 4], [3, 6]])

    Z = pca.transform([[3, 4]])

    np.testing.assert_allclose(Z, [[1 / 5, 2 / np.sqrt(5)]], atol=1e-12)
    np.testing.assert_allclose(pca.inverse_transform(Z), [[3, 4]], atol=1e-12)


def test_pca_float_threshold_equal_to_cumulative_ratio_needs_the_next_component() -> (
    None
):
    # Ratios are exactly [0.5, 0.5]: one component reaches 0.5 but does not
    # exceed it, so the strictly-greater rule keeps both.
    X = [[1, 0], [-1, 0], [0, 1], [0, -1]]

    ours = PCA(n_components=0.5).fit(X)
    ref = sk_decomposition.PCA(n_components=0.5, svd_solver="full").fit(X)

    assert ours.n_components_ == 2
    assert ours.n_components_ == ref.n_components_
