# TabMini

We introduce `TabMini`, the first tabular benchmark suite specifically for the low-data regime. Building on prior work ([Knauer et al., 2024](https://arxiv.org/abs/2409.01635)), `TabMini` includes additional curation steps to exclude datasets that are deprecated, derived from time series or images, outliers, ethically sensitive, or contain personally identifiable information. Our suite encompasses a diverse collection of [25 binary classification datasets](https://github.com/RicardoKnauer/TabMini/blob/master/tabmini/data/data_info.py) from 11 countries (predominantly the USA) and 9 domains (predominantly healthcare), and can be used to compare state-of-the-art machine learning methods, i.e., automated machine learning (AutoML) frameworks and off-the-shelf deep neural networks, against baselines such as logistic regression in the data-scarce setting.

![Critical difference diagram comparing HyperFast, logistic regression, AutoPrognosis, AutoGluon, and TabPFN.](cdd.svg)

### Installation/Development

This project was developed using a devcontainer, which is defined in the `.devcontainer` folder.

**Python 3.10 or 3.11** (x86_64) is required. Python 3.12 is not supported because `autogluon==1.0.0` (pinned) does not allow it.

For development, `requirements/requirements.txt` contains the fully pinned dependency set; install it first, then the package:

```bash
pip install -r requirements/requirements.txt
pip install .
```

Note that the full set is large: it pulls `torch`, `tensorflow`, and the associated CUDA
libraries (~10 GB installed). To run a single framework, install only its pinned subset,
e.g. `pip install -r requirements/requirements_xgboost.txt` — the package imports each
framework lazily, so an estimator is only required when it is actually selected.

The Docker builds (`Dockerfile`, used by `execute_tabmini.sh` / `orchestrate.py`) install
exactly these per-framework subsets into a pinned Python 3.11 base image.

#### Contributing

If you want to extend the baseline of the benchmark suite, see `/tabmini/estimators/__init__.py`.
By default, all estimators present in the `_ESTIMATORS` dictionary will be included in the benchmark suite.
You only need to implement `BaseEstimator`, `ClassifierMixin`, and add it to the dictionary.
(Or, adhering to the [scikit-learn API](https://scikit-learn.org/stable/developers/develop.html#rolling-your-own-estimator), you can ducktype as a classifier).

## Usage - Package

The `TabMini` benchmark suite is designed to be imported into your Python project, however, it can also be used as a
standalone package. The package is designed to be used in the following way:

```python
from pathlib import Path

from yourpackage import YourEstimator

import tabmini

# Load the dataset
# Tabmini also provides a dummy dataset for testing purposes, you can load it with tabmini.load_dummy_dataset() 
# If reduced is set to True, the dataset will exclude all the data that has been used to meta-train TabPFN
dataset = tabmini.load_dataset(reduced=False)

# Prepare the estimator you want to benchmark against the other estimators
estimator = YourEstimator()

# Perform the comparison (returns (test_results, train_results))
test_results, train_results = tabmini.compare(
    "MyEstimator",
    estimator,
    dataset,
    working_directory=Path.cwd() / "results",
    scoring_method="roc_auc",
    cv=3,
    time_limit=3600,
    device="cpu"
)

# Generate the meta-feature analysis
meta_features = tabmini.get_meta_feature_analysis(dataset, test_results, "MyEstimator", correlation_method="spearman")

# Save the results and meta-feature analysis to a CSV file
test_results.to_csv("results.csv")
meta_features.to_csv("meta_features.csv")
```

For more information on the available functions, including passing individual arguments to the estimators, 
see the function documentation in the `tabmini` module.

If you wish to selectively include or exclude estimators from the benchmark suite, you can do so by passing the
`methods` argument to the `compare` function. This argument should be a set of the estimator names you wish to include.

```python
from tabmini.estimators import get_available_methods

# Please note that includes and excludes are case-sensitive
example_exclude = get_available_methods() - {"XGBoost", "CatBoost", "LightGBM"}
example_include = {"XGBoost", "CatBoost", "LightGBM"}

test_scores, train_scores = tabmini.compare(
    method_name,
    estimator,
    dataset,
    working_directory,
    scoring_method="roc_auc",
    cv=3,
    methods=example_exclude,  # type: ignore
    time_limit=3600,
    device="cpu",
)
```

### Scoring and time limits

**Scorers.** `scoring_method` accepts any sklearn classifier scoring string. Typical choices are `roc_auc`
(the default), `accuracy`, `f1`, and `neg_log_loss`. The subject estimator must implement `fit` plus the
response interface the scorer needs (`predict` for `accuracy`/`f1`, `predict_proba` for `neg_log_loss`,
`predict_proba` or `decision_function` for `roc_auc`); otherwise `compare` raises a `ValueError` naming the
missing interface.

**Binary targets only.** Targets are normalized to `{0, 1}` (the largest label becomes `1`, so `1/2` or
`-1/1` encodings work). Targets with more than 2 unique values raise a `ValueError` naming the dataset —
there is no silent binarization.

**Per-fold time limit.** Every CV fold of every method — including the subject estimator — runs in an isolated
worker process with a wall-clock budget of `time_limit` seconds. On timeout the worker's *entire process
tree* (the worker, the estimator's own multiprocessing children, subprocesses) is terminated, so the
underlying training actually stops (not just the wait), and that fold is scored `NaN`. Folds run sequentially
— exactly one worker at a time — so the total budget per method is at most `cv * time_limit`. The estimator's
own `n_jobs`-style parameters still control *inner* parallelism inside a fold; the two levels are independent.
The hard timeout works on all supported platforms: on POSIX the worker leads its own process group and is
killed via the group; on Windows a subprocess worker is terminated with `taskkill /F /T`. There is no
in-process fallback that could let a run away training keep running. The deadline is a hard wall-clock
bound on the worker's lifetime: once a fold's result is written, the worker reaps its own process tree and
exits immediately, and the parent waits for the worker only until the deadline — a worker stuck in
interpreter shutdown (e.g. loky teardown on recent joblib versions) can neither extend the fold's wall
time nor outlive the call.

**Known limitation — do not pre-fit parallel estimators in the calling process.** Pass an *unfitted*
estimator to `compare` (as `example.py` does): the fold workers fit it. If the process that calls
`compare` has already run a joblib/loky pool first (e.g. it fitted an `n_jobs > 1` estimator earlier in
the same script), the inherited loky state can deadlock the forked fold workers on recent joblib
versions (>= 1.6, observed on Python 3.10 and 3.11); the affected folds then exceed their per-fold
deadline and are recorded as `NaN` with a `timeout` diagnostics row. Running the benchmark from a fresh
process avoids this entirely.

**NaN failure semantics.** Skipped (time limit below the method's minimum), failed, or timed-out methods and
folds are recorded as `NaN` — never `0.0` or any other fabricated value. Rows are never dropped or imputed:
the benchmark continues with the remaining folds, methods, and datasets. The reason for every `NaN` is printed
to stdout **and** stored in `score_diagnostics_{time_limit}s.csv` in the working directory (one row per fold
outcome and skip: scope, method, fold, status, reason) — that CSV is the only place where reasons are kept.
If any fold of a method on a dataset is `NaN`, the dataset-level score is `NaN` as well.

**Model-preparation stage (checkpoint models).** Checkpoint-based methods (TabPFN, HyperFast) need a
pretrained model before they can train. Their lifecycle is three separate stages: (1) package installation,
(2) model download, (3) per-fold training. Stage 2 runs **once per method, in the parent process, before any
fold starts**, so the download is never charged against a fold's time budget. The download validates the HTTP
status of the response (a failed download can never be mistaken for a checkpoint) and writes atomically.
Downloaded checkpoints are cached under the working directory —
`{workdir}/tabpfn/models_diff/prior_diff_real_checkpoint_n_0_epoch_42.cpkt` (TabPFN 0.1.11) and
`{workdir}/hyperfast/hyperfast.ckpt` (HyperFast) — and reused on later runs without network I/O.
If preparation fails (network error, dead URL, non-writable directory), the method is scored `NaN` with a
diagnostics row, and the benchmark continues with the remaining methods.

**Hyperparameters.** When the subject estimator exposes `best_params_` (e.g. when it is a `GridSearchCV`),
the parameters of the best completed fold are saved per dataset as
`best_params_{method}_{dataset}_{time_limit}s.csv` in the working directory.

**`n_jobs`.** CV folds are sequential subprocesses, so `n_jobs` no longer parallelizes folds (the parameter is
accepted for API compatibility). Inner parallelism within a fold is controlled by the estimator's own
`n_jobs`-style parameters, e.g. via `kwargs_per_classifier`.

**Python versions.** Exactly **3.10–3.11** (`python_requires>=3.10,<3.12`). Python 3.12 is not supported
(`autogluon==1.0.0` requires `Python <3.12`). The Docker and devcontainer images pin Python 3.11.4
(`continuumio/miniconda3:23.5.2-0`). Supported platforms: Linux x86_64 (primary) and Windows x86_64.

## Usage - Standalone

To run each framework in the benchmark suite within its own Docker container, execute the `orchestrate.py`
script. `python orchestrate.py` uses the defaults (frameworks `xgboost`, `lightgbm`, and `catboost`, time limit
`120` seconds); to customize, call `main(frameworks=[...], time_limits=[...])` from Python (e.g. replace the
`main()` call at the bottom of the script) with your lists of frameworks and time budgets.

### How It Works

The script will:
1. Build a separate, slim Docker **image** for each framework (each image installs only that framework's
   pinned requirements, `requirements/requirements_<framework>.txt`).
2. Run one container per framework, parallelized within each time budget.

`execute_tabmini.sh` resolves the output directory to an absolute host path before mounting it, stops
immediately if the image build fails, propagates the container's exact exit code, and verifies that the
expected `results_<time_limit>.csv` exists and is non-empty before it reports success. Failed runs
(non-zero exit code) are printed as `FAILED` and **never aggregated**. No TTY is required, so the script
works from cron/CI and from `orchestrate.py`.

### Output Structure

- Results for each framework will be saved in:  
  `workdir/Exp_{date}_{time}/{framework}/`  
  Each experiment will be stored in a separate file.

- At the end of the session, all results will be consolidated into:  
  `workdir/Exp_{date}_{time}/aggregated_results_{time_limit}.csv`

  Each aggregation file is scoped to its time budget, and re-running a framework
  only refreshes that framework's column (idempotent upsert, no duplicate columns).

A single `execute_tabmini.sh <framework> <output_dir> <time_limit>` run stores
everything under `<output_dir>` (the only path mounted into the container), so
all of it survives container removal (`--rm`):

- `<output_dir>/results_{time_limit}.csv` and
  `<output_dir>/meta_features_analysis_{time_limit}.csv` — the scores and the
  meta-feature analysis;
- `<output_dir>/workdir/run_{timestamp}_{pid}/` — that run's artifacts:
  `score_diagnostics_{time_limit}s.csv` (one row per fold outcome and skip —
  the only place where timeout/failure/skip reasons are stored, so every NaN
  in the results has an explanation here) and
  `best_params_{method}_{dataset}_{time_limit}s.csv` (the subject's tuned
  hyperparameters per dataset);
- `<output_dir>/workdir/cache/` — a model-checkpoint cache shared across runs:
  a valid checkpoint (verified by its pinned sha256) is reused by later runs
  with no network I/O, so re-running the same framework against the same
  output directory does not re-download multi-GB models.

### Default Behavior

By default, the script runs the `example.py` script (detailed in the next section), which provides a demonstration of the `TabMini` benchmark suite. You can replace the example implementation (logistic regression) with your own estimator as needed.

## Example

For example usage, see `example.py`. This file is supposed to show how 
`TabMini` may be used. In the script, we demonstrate how to:

- Implement an estimator that is supposed to be compared to the other estimators (AutoGluon, AutoPrognosis, Hyperfast, TabPFN)
- Load the dataset
- Perform the comparison
- Save the results to a CSV file
- Load the results from a CSV file
- Perform a meta-feature analysis
- Save the meta-feature analysis to a CSV file.

`example.py` also contains the script that was used to generate the results in the paper.

## License

This project is licensed under the [MIT License](https://github.com/RicardoKnauer/TabMini/blob/master/LICENSE). See the `LICENSE` file for details.

## Authors

- Ricardo Knauer (HTW Berlin)
- Marvin Grimm (HTW Berlin)
- Abdelrahman Elsharkawi (HTW Berlin)
