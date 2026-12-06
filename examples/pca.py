"""PCA on correlated synthetic data: projection, variance and reconstruction.

Run with ``uv run python examples/pca.py``.
"""

import numpy as np

from mlfs.decomposition import PCA

try:
    import sklearn.decomposition as sk_decomposition
except ImportError:  # scikit-learn is optional here
    sk_decomposition = None


def main() -> None:
    """Run the demo."""
    rng = np.random.default_rng(0)
    # 6 observed features driven by 3 latent factors plus a little noise, so
    # most of the variance lives in a 3-dimensional subspace.
    latent = rng.normal(size=(500, 3)) * np.array([5.0, 2.0, 1.0])
    mixing = rng.normal(size=(3, 6))
    X = latent @ mixing + 0.3 * rng.normal(size=(500, 6)) + 10.0

    pca = PCA(n_components=2).fit(X)
    X_2d = pca.transform(X)
    print(f"Projected {X.shape} data to {X_2d.shape}.")
    print("Explained variance ratio:", np.round(pca.explained_variance_ratio_, 3))
    print(f"Variance kept by 2 components: {pca.explained_variance_ratio_.sum():.1%}")

    pca_95 = PCA(n_components=0.95).fit(X)
    print(f"Components needed to keep 95% of the variance: {pca_95.n_components_}")

    print("\nReconstruction error versus number of components:")
    for k in range(1, X.shape[1] + 1):
        model = PCA(n_components=k).fit(X)
        X_back = model.inverse_transform(model.transform(X))
        mse = float(np.mean((X - X_back) ** 2))
        print(f"  k={k}: mean squared error = {mse:.4f}")

    white = PCA(whiten=True).fit_transform(X)
    print("\nWhitened component variances:", np.round(white.var(axis=0, ddof=1), 3))

    if sk_decomposition is not None:
        reference = sk_decomposition.PCA(n_components=2, svd_solver="full").fit(X)
        close = np.allclose(pca.components_, reference.components_)
        print(f"\nComponents match scikit-learn: {close}")
        close = np.allclose(X_2d, reference.transform(X))
        print(f"Projection matches scikit-learn: {close}")


if __name__ == "__main__":
    main()
