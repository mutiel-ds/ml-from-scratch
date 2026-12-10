# ml-from-scratch

[![CI](https://github.com/mutiel-ds/ml-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/mutiel-ds/ml-from-scratch/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
![Typed](https://img.shields.io/badge/typing-mypy%20strict-informational)

Classic machine learning algorithms implemented **from scratch in NumPy**,
built like a real library: a consistent scikit-learn-style API, strict typing,
tests that check every algorithm against scikit-learn, and CI on every push.

The goal is to show how these algorithms actually work, in code that is clean
enough to reuse.

## Algorithms

| Algorithm | Import | Status |
|---|---|---|
| Linear regression | `mlfs.linear_model.LinearRegression` | Done |
| Ridge regression | `mlfs.linear_model.Ridge` | Done |
| Logistic regression (binary and multiclass) | `mlfs.linear_model.LogisticRegression` | Done |
| k-nearest neighbors | `mlfs.neighbors.KNeighborsClassifier`, `KNeighborsRegressor` | Done |
| k-means (k-means++ initialization) | `mlfs.cluster.KMeans` | Done |
| Decision tree (CART) | `mlfs.tree.DecisionTreeClassifier`, `DecisionTreeRegressor` | Done |
| Gaussian Naive Bayes | `mlfs.naive_bayes.GaussianNB` | Done |
| PCA | `mlfs.decomposition.PCA` | Done |
| Standardization | `mlfs.preprocessing.StandardScaler` | Done |
| One-vs-rest (any classifier to multiclass) | `mlfs.multiclass.OneVsRestClassifier` | Done |

Also available: `mlfs.model_selection.train_test_split` (with stratification),
metrics (`mean_squared_error`, `r2_score`, `accuracy_score`, `log_loss`), input
validation, and the estimator base classes with `clone`. See
[docs/ROADMAP.md](docs/ROADMAP.md) for progress.

## Installation

Install straight from GitHub (pin a tag for reproducible projects):

```bash
uv add "ml-from-scratch @ git+https://github.com/mutiel-ds/ml-from-scratch"
```

or with pip:

```bash
pip install "git+https://github.com/mutiel-ds/ml-from-scratch"
```

The package is called `ml-from-scratch`, and you import it as `mlfs`
(Machine Learning From Scratch):

```python
from mlfs.linear_model import LinearRegression
from mlfs.metrics import r2_score

X = [[0.0], [1.0], [2.0], [3.0]]
y = [1.0, 3.0, 5.0, 7.0]  # y = 2x + 1

model = LinearRegression().fit(X, y)
print(model.coef_, model.intercept_)  # [2.] 1.0
print(r2_score(y, model.predict(X)))  # 1.0
```

[`examples/linear_regression.py`](examples/linear_regression.py) compares the
closed-form solver, gradient descent, L-BFGS, mini-batch SGD and a by-hand
implementation, shows how the SGD step size affects accuracy, and times them
against scikit-learn.

[`examples/ridge.py`](examples/ridge.py) shows how ridge shrinks the weights,
why it stays stable with nearly collinear features, and benchmarks its five
solvers (`solve`, augmented `lstsq`, gradient descent, L-BFGS and SGD).

[`examples/logistic_regression.py`](examples/logistic_regression.py) classifies
string labels with two and three classes (softmax), shows the effect of
regularization and feature scaling, explains why separable data needs
`alpha > 0`, and benchmarks the L-BFGS, gradient descent and SGD solvers
against scikit-learn.

[`examples/knn.py`](examples/knn.py) shows the bias/variance trade-off in
`n_neighbors` and why distance-based models need scaled features.

[`examples/naive_bayes.py`](examples/naive_bayes.py) shows how class priors
shift the decision and why `var_smoothing` matters for constant features.

[`examples/kmeans.py`](examples/kmeans.py) uses the elbow method and compares
k-means++ with random initialization.

[`examples/pca.py`](examples/pca.py) projects correlated data to 2-D, finds how
many components keep 95% of the variance and measures reconstruction error.

[`examples/decision_tree.py`](examples/decision_tree.py) prints the rules a
tree learns, fits a piecewise constant curve, shows overfitting as
`max_depth` grows and ranks features by importance.

[`examples/standard_scaler.py`](examples/standard_scaler.py) shows why scaling
matters: kNN accuracy and gradient-descent iterations with and without it,
fitting the scaler on the training split only.

[`examples/one_vs_rest.py`](examples/one_vs_rest.py) compares one-vs-rest with
softmax logistic regression on the same multiclass data, and wraps a
decision tree.

## Design

Every estimator follows the same contract, defined in
[`mlfs/base.py`](src/mlfs/base.py):

- hyperparameters go in `__init__` and are stored unchanged;
- `fit(X, y)` validates its inputs, learns, and returns `self`;
- learned values live in attributes with a trailing underscore (`coef_`);
- using an estimator before `fit` raises `NotFittedError`.

The contract is enforced by tests, not just documented:
[`check_estimator`](src/mlfs/utils/estimator_checks.py) runs the same checks
against every algorithm, and it also works for your own estimators built on
`mlfs.base`.

NumPy is the only runtime dependency. scikit-learn is used only in the test
suite, as a reference to check results against, and optionally in the
examples for timing comparisons.

## Development

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                        # create the environment
uv run pre-commit install      # run checks on every commit
uv run pytest --cov            # tests with coverage
uv run ruff check              # lint
uv run mypy                    # strict type checking
uv run mutmut run "mlfs.cluster*"   # mutation testing (Linux, macOS or WSL)
```

Mutation testing checks that the tests would catch real bugs: mutmut makes
small changes to the code and expects some test to fail for each one. It is
too slow for every push, so it runs on demand in the
[Mutation testing](.github/workflows/mutation.yml) workflow, which takes a
module pattern and lists every surviving mutant in the run summary.

## Project layout

```
src/mlfs/
├── base.py                # estimator base classes, clone, check_is_fitted
├── exceptions.py          # NotFittedError, ConvergenceWarning
├── cluster/               # KMeans
├── decomposition/         # PCA
├── linear_model/          # LinearRegression, Ridge, LogisticRegression
├── naive_bayes/           # GaussianNB
├── neighbors/             # KNeighborsClassifier, KNeighborsRegressor
├── preprocessing/         # StandardScaler
├── tree/                  # DecisionTreeClassifier, DecisionTreeRegressor
├── metrics/               # regression and classification metrics
├── multiclass/            # OneVsRestClassifier
├── model_selection/       # train_test_split
└── utils/
    ├── validation.py      # input validation shared by all estimators
    └── estimator_checks.py
tests/                     # mirrors src/mlfs
examples/                  # runnable scripts using the public API
```

## License

[MIT](LICENSE)
