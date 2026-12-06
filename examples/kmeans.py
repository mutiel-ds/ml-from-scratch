"""K-means clustering: blobs, the elbow method, seeding strategies.

Run with ``uv run python examples/kmeans.py``.

1. Cluster three synthetic blobs and predict the cluster of new points.
2. The elbow method: inertia versus the number of clusters.
3. k-means++ versus random initialization: final inertia and iterations
   across seeds, with a single run each so that seeding quality is visible.
4. Comparison with scikit-learn's ``KMeans`` when it is installed.
"""

import numpy as np
from numpy.typing import NDArray

from mlfs.cluster import KMeans


def make_blobs(
    n_per_cluster: int = 100, seed: int = 0
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Return five 2-D Gaussian blobs and the index of the blob of each point."""
    rng = np.random.default_rng(seed)
    centers = np.array([[0, 0], [8, 0], [0, 8], [8, 8], [4, 4]], dtype=np.float64)
    X = np.vstack([c + rng.normal(size=(n_per_cluster, 2)) for c in centers])
    truth = np.repeat(np.arange(len(centers)), n_per_cluster).astype(np.int64)
    return X, truth


def show_clustering() -> None:
    """Fit k-means on the blobs and assign new points."""
    X, truth = make_blobs()
    model = KMeans(n_clusters=5, random_state=0).fit(X)

    print("Clustering five blobs")
    print(f"  inertia = {model.inertia_:.1f}, iterations = {model.n_iter_}")
    print("  centers (rounded):")
    for center in model.cluster_centers_[np.lexsort(model.cluster_centers_.T)]:
        print(f"    {np.round(center, 2)}")
    # Cluster indices are arbitrary, so measure agreement per true blob: how
    # many of its points share its most common cluster.
    purity = np.mean(
        [
            np.bincount(model.labels_[truth == blob]).max() / np.sum(truth == blob)
            for blob in np.unique(truth)
        ]
    )
    print(f"  mean blob purity = {purity:.3f}")
    new_points = np.array([[0.5, 0.5], [7.5, 7.5]])
    print(f"  clusters of {new_points.tolist()}: {model.predict(new_points)}\n")


def show_elbow() -> None:
    """Print inertia for growing k: it always falls, but the gain flattens."""
    X, _ = make_blobs()
    print("Elbow method (the true number of blobs is 5)")
    total = KMeans(n_clusters=1).fit(X).inertia_
    previous = total
    for k in range(1, 9):
        inertia = KMeans(n_clusters=k, random_state=0).fit(X).inertia_
        bar = "#" * int(40 * inertia / total)
        print(f"  k={k}: inertia = {inertia:8.1f}  (-{previous - inertia:7.1f})  {bar}")
        previous = inertia
    print("  The drop is large up to k=5 and small afterwards: the elbow.\n")


def compare_initializations(n_seeds: int = 20) -> None:
    """Compare seeding strategies with a single initialization per seed."""
    X, _ = make_blobs()
    print(f"k-means++ vs random initialization ({n_seeds} seeds, n_init=1)")
    for init in ("k-means++", "random"):
        inertias, iterations = [], []
        for seed in range(n_seeds):
            model = KMeans(n_clusters=5, init=init, n_init=1, random_state=seed)
            model.fit(X)
            inertias.append(model.inertia_)
            iterations.append(model.n_iter_)
        print(
            f"  {init:>9}: inertia mean = {np.mean(inertias):7.1f}, "
            f"worst = {np.max(inertias):7.1f}, "
            f"iterations mean = {np.mean(iterations):4.1f}"
        )
    print("  Bad random seeds get stuck in local minima; k-means++ rarely does.\n")


def compare_with_scikit_learn() -> None:
    """Compare with scikit-learn if it is installed."""
    try:
        from sklearn.cluster import KMeans as SklearnKMeans
    except ImportError:
        print("scikit-learn is not installed; skipping the comparison.")
        return

    X, _ = make_blobs()
    ours = KMeans(n_clusters=5, random_state=0).fit(X)
    theirs = SklearnKMeans(n_clusters=5, n_init=10, random_state=0).fit(X)
    print("Comparison with scikit-learn (n_init=10)")
    print(f"  mlfs:         inertia = {ours.inertia_:.3f}")
    print(f"  scikit-learn: inertia = {theirs.inertia_:.3f}")

    # Same starting centers: the two implementations then follow the same path.
    init = X[np.random.default_rng(1).choice(len(X), size=5, replace=False)]
    ours_fixed = KMeans(n_clusters=5, init=init).fit(X)
    theirs_fixed = SklearnKMeans(
        n_clusters=5, init=init, n_init=1, algorithm="lloyd"
    ).fit(X)
    same = np.array_equal(ours_fixed.labels_, theirs_fixed.labels_)
    print(f"  same explicit init -> identical labels: {same}")
    print(f"  iterations: mlfs={ours_fixed.n_iter_}, sklearn={theirs_fixed.n_iter_}")


if __name__ == "__main__":
    show_clustering()
    show_elbow()
    compare_initializations()
    compare_with_scikit_learn()
