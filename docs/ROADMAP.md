# Roadmap

Maintained by the coordinator session. Each algorithm is built in its own
session, worktree and branch, following the rules in `CLAUDE.md`. The branch
column gives the short name; the app creates the branch as
`claude/<name>-<suffix>`, which is merged into `main` with `--no-ff`.

## Phase 0: foundation

| Item | Status |
|---|---|
| Installable package (`src/mlfs`, hatchling, `py.typed`, Python 3.11+) | Done |
| Estimator base classes and `NotFittedError` (`mlfs.base`) | Done |
| Input validation helpers (`mlfs.utils.validation`) | Done |
| Shared contract checks (`mlfs.utils.estimator_checks`) | Done |
| Metrics: `mean_squared_error`, `r2_score`, `accuracy_score` | Done |
| Tooling: ruff, mypy (strict), pytest + coverage, pre-commit, GitHub Actions | Done |
| Runtime and dev dependencies installed with uv | Done |

## Phase 1: reference implementation

| Algorithm | Module | Branch | Status |
|---|---|---|---|
| Linear regression (least squares + gradient descent) | `mlfs.linear_model` | `linear-regression` | Done |

What the first session taught us, now reflected in `CLAUDE.md` and the
`mlfs-testing` skill:

- `ConvergenceWarning` (in `mlfs.exceptions`) is the shared warning for
  iterative solvers that hit `max_iter`.
- Examples use only the public API and may import scikit-learn optionally.
- `assert_allclose` needs `atol` whenever an expected value is 0, and tests
  that inspect the call stack are skipped under mutmut and checked by hand.

## Phase 2: parallel algorithm sessions

| Algorithm | Module | Branch | Status |
|---|---|---|---|
| Ridge regression (`solve`, augmented `lstsq`, gradient descent) | `mlfs.linear_model` | `ridge` | Done |
| Logistic regression (binary, L2, gradient descent) | `mlfs.linear_model` | `logistic-regression` | Done |
| Multiclass logistic regression (softmax; `coef_` is `(1, n_features)` for two classes, `(n_classes, n_features)` otherwise) | `mlfs.linear_model` | `logistic-multiclass` | Done |
| k-nearest neighbors (`KNeighborsClassifier`, `KNeighborsRegressor`) | `mlfs.neighbors` | `knn` | Done |
| k-means (k-means++ init) | `mlfs.cluster` | `kmeans` | Done |
| Decision tree (CART) | `mlfs.tree` | `decision-tree` | Done |
| Gaussian Naive Bayes | `mlfs.naive_bayes` | `naive-bayes` | Done |
| PCA | `mlfs.decomposition` | `pca` | Done |
| Train/test split | `mlfs.model_selection` | `train-test-split` | Done |

Notes:

- `BaseClusterer` is in `mlfs.base` (`labels_`, `predict`, inherited
  `fit_predict`), and `check_estimator` runs `check_clusterer_labels` on
  clusterers.
- Classifiers encode labels with the shared `encode_labels` in
  `mlfs.utils.validation` (sorted classes, NaN and infinite labels
  rejected), which replaced three private copies.
- mutmut refuses native Windows, so the Phase 2 modules were mutation-tested
  with the on-demand **Mutation testing** workflow
  (`.github/workflows/mutation.yml`), which runs on Linux with single-threaded
  BLAS (multi-threaded BLAS made harmless mutants time out).
  - `mlfs.cluster*`: 367 of 398 killed; the 31 survivors are equivalent
    (einsum subscript case, `copy=`/`out=` flags, dead initial values,
    exact ties).
  - `mlfs.utils.validation*`: 85 of 88 killed; the 3 survivors are equivalent
    (`None` for a boolean flag, a substring test on dtype kinds).
  - `mlfs.naive_bayes*`: 162 of 165 killed; the 3 survivors are equivalent
    (`None` for a boolean flag, `astype(None)` is float64, `minlength` is
    redundant because every class occurs).
  - `mlfs.decomposition*`: 130 of 135 killed; the 5 survivors are equivalent
    (`full_matrices` variants keep the same leading components, dividing by
    a sign of +/-1, a comparison exactly at machine epsilon).
  - `mlfs.neighbors*`: 259 of 271 killed; the 12 survivors are equivalent
    (default `axis` and case-insensitive `kind`, einsum subscript case,
    placeholders that are never read). Partitioning at `k - 2` instead of
    `k - 1` is invisible on small data, because NumPy fully sorts short rows,
    so `test_kneighbors_on_a_large_training_set_matches_a_full_sort` uses 300
    training points.
  - `mlfs.tree*`: 448 of 478 killed, plus 1 timeout (a midpoint that rounds
    up sends both samples left, so the tree never stops growing); the 29
    survivors are equivalent (`dtype` that NumPy infers anyway, `None`
    becoming NaN, root placeholders, `<` against `<=` on exact float ties,
    entropy placeholders multiplied by zero, `argsort` kind). Importances are
    tested with a total decrease below 1, and the tie tolerance with targets
    around 1e6, where rounding noise would otherwise pick a mirrored feature.
  - `mlfs.model_selection*`: 233 of 238 killed; the 5 survivors are
    equivalent (`argsort` kind on already shuffled ties, a redundant
    `minlength`, an unused permutation when no share needs rounding, which
    changes which valid split a seed gives but not its validity).
- The decision tree splits impure nodes even when the best split does not
  decrease the impurity, as scikit-learn does, so XOR-like data is learned.
- Iterative solvers use the shared `gradient_descent` and
  `check_gradient_descent_params` in `mlfs.utils._optimize` (extracted from
  `LinearRegression` and `Ridge`); each estimator supplies only its gradient.
  In Phase 3 the same estimators, and `LogisticRegression`, also offer the
  shared `lbfgs`, which takes the loss and its gradient.
- Sessions sharing a subpackage (`linear_model`) only conflict on its
  `__init__.py` exports; the coordinator resolves those when merging.

## Phase 3: optimizers and extensions

Shared infrastructure owned by the coordinator, then small changes in each
estimator.

| Item | Module | Status |
|---|---|---|
| `log_loss` metric (the loss value that second-order and quasi-Newton solvers need) | `mlfs.metrics` | Done |
| L-BFGS with a strong Wolfe line search as a shared solver (`lbfgs`, `check_lbfgs_params`), tested against SciPy | `mlfs.utils._optimize` | Done |
| L-BFGS offered in `LogisticRegression` through a `solver` hyperparameter (`"lbfgs"`, the default, or `"gradient_descent"`) | `mlfs.linear_model` | Done |
| L-BFGS offered in `LinearRegression` and `Ridge` through `solver="lbfgs"`; the closed-form solvers stay the defaults | `mlfs.linear_model` | Done |
| Mini-batch stochastic gradient descent as a shared solver (`sgd`, `check_sgd_params`): shuffled batches each epoch, stopping when the loss stops improving by `tol` for `n_iter_no_change` epochs, as in scikit-learn | `mlfs.utils._optimize` | Done |
| SGD offered in `LinearRegression`, `Ridge` and `LogisticRegression` through `solver="sgd"` (with `batch_size`, `n_iter_no_change` and `random_state`); the previous defaults are unchanged | `mlfs.linear_model` | Done |
| The shared solver checks reject a NaN or infinite `learning_rate` or `tol` | `mlfs.utils._optimize` | Done |
| Standardization transformer (`StandardScaler`) | `mlfs.preprocessing` | Done |
| One-vs-rest wrapper for any binary classifier | `mlfs.multiclass` | Done |
| `check_estimator` also checks classifiers on three classes (`check_classifier_multiclass`), with `expected_failed_checks` for combinations that cannot pass by design | `mlfs.utils.estimator_checks` | Done |
| `clone` for meta-estimators (copies hyperparameters, clones nested estimators unfitted) | `mlfs.base` | Done |

Mutation testing so far:

- `mlfs.preprocessing*`: all 92 mutants killed.
- `mlfs.metrics*`: 169 of 172 killed; the 3 survivors pass
  `ensure_2d=None`, which acts as `False`. `log_loss` tests cover a negative
  value in a row that sums to 1, a value above 1 alone, the absolute row-sum
  tolerance and clipping at `1 - eps`.
- `mlfs.utils.estimator_checks*`: 396 of 430 killed after the
  meta-estimator fix and a test for a nested estimator with a private
  `_cache_` attribute (not a fitted attribute); the 34 survivors are
  equivalent: other seeds, coefficients or shapes for the generated test data,
  another wrong feature count or NaN position, and `y=None` where `y` is
  ignored or rejected anyway. Tests make sure classifiers and clusterers still
  run the general checks, and that a skipped check does not stop the ones after
  it.
- `mlfs.multiclass*`: 148 of 157 killed once the error-message tests were
  made exact; the 9 survivors are equivalent
  (`dtype` of arrays that are already float or integer, 0/1 targets as floats,
  a placeholder divisor that `np.where` never selects, `y_numeric=None`).
- `mlfs.utils._optimize*`: 328 of 360 killed before SGD (320 in the first
  run; the new tests cover an exact message match, overflow in a rejected
  trial step, the length of the first step with and without curvature, the c1
  and c2 tests inside the line search, and a bracket wider than 1 in the
  interpolation). With SGD, 424 of 462 killed; a divergence test whose single
  long epoch reaches `inf - inf` then killed SGD's two `invalid="ignore"`
  mutants. After the solver checks began rejecting NaN and infinite values,
  435 of 471 killed, including every new `isfinite` mutant. The 36 survivors
  are equivalent or out of reach of a test:
  - `stacklevel` mutants: the tests that check where a warning points are
    skipped under mutmut, whose wrapper adds a stack frame;
  - `strict=` in `zip` over lists that always have the same length;
  - `invalid="ignore"` in `gradient_descent`, which only matters when the
    caller's gradient produces NaN;
  - comparisons that differ only at an exact tie (`>=` against `>`, or `<=`
    against `<`), including slope tests already settled because a zero slope
    always meets the curvature condition;
  - other branches of the line-search bracket logic that change which of
    several valid steps is taken, but not the minimum L-BFGS reaches;
  - the starting value of SGD's no-improvement counter, which the first
    epoch always resets because any finite loss beats the initial best of
    `inf`.
- `mlfs.linear_model*` with the SGD solver: 982 of 989 killed, every SGD
  mutant included. The 7 survivors are the equivalent ones listed below for
  each module.
- `mlfs.linear_model._logistic_regression*` (with the L-BFGS solver): 403 of
  408 killed (399 before two tests that shift the softmax and the log-sum-exp
  by each row's largest score, not the whole array's, which gives NaN or
  `log(0)` when rows differ by thousands). The 5 survivors are equivalent: `z <= 0` in the sigmoid (both branches give 0.5 at zero),
  `reshape(..., -2)` (NumPy infers any negative size), a constant 1 instead of
  0 for the missing intercepts (softmax ignores a shared shift), and
  `y_numeric=None` or `astype(None)`, which act as `False` and float64.
- `mlfs.linear_model._linear_regression*` and `_ridge*` (with the L-BFGS
  solver): 135 of 136 and 199 of 200 killed. A test with a target offset of
  `1e9` in each module catches adding the mean of `y` instead of subtracting
  it: the weights are the same in exact arithmetic but lose about 100 times
  more precision. The one survivor in each drops `rcond=None` from
  `np.linalg.lstsq`, which since NumPy 2.0 is already the default
  (equivalent).
- `check_fitted_attributes` compares a hyperparameter that is an estimator by
  class and, recursively, by its hyperparameters, and fails if `fit` trains the
  given estimator instead of a `clone` of it. Before, every meta-estimator
  failed it, because estimators compare by identity.
- The StandardScaler property tests keep nonzero values above `1e-100` in
  magnitude: below about `1e-154` the variance underflows into subnormal
  floats, and no scaler (scikit-learn included) can standardize exactly.

Why later: plain gradient descent is 25 to 250 times slower than
scikit-learn's L-BFGS in `examples/logistic_regression.py`, but a faster
solver serves every iterative model, so it is built once, after the Phase 2
algorithms give the library more breadth. It also fixes a usability gap:
multiclass `LogisticRegression` often needs more than the default
`max_iter=1000` with plain gradient descent.

`LogisticRegression` now defaults to L-BFGS. In the same example it is 30 to
300 times faster than gradient descent and close to scikit-learn's speed
(about 10 ms on 20,000 samples and 30 features). Because the line search
compares loss values, L-BFGS cannot reach a gradient norm much below `1e-9`:
past that point a step lowers the loss by less than float64 rounding, so a
tighter `tol` ends with a `ConvergenceWarning`. An approximate Wolfe
condition (Hager and Zhang) would remove that limit if it ever matters.

SGD is offered for completeness and for data too large for a full gradient,
not for speed: on the small data in the examples it is much slower than
L-BFGS and the closed forms. A mini-batch gradient averages the data term over
the batch but keeps the penalty's `1/n` with the full number of samples, so
the batch gradients are unbiased estimates of the full one and an epoch
penalizes as much as a full-gradient step. A batch of every sample uses the
data in its original order, so SGD with one batch per epoch matches gradient
descent exactly. Its stopping rule follows scikit-learn: `tol` is the smallest
drop of the full loss that counts as an improvement, not a gradient norm,
because with a constant step the weights keep moving around the minimum on
noisy data.
