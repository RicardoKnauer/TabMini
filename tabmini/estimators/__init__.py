from pathlib import Path
from typing import Callable
import importlib

from sklearn.base import BaseEstimator
from sklearn.metrics import get_scorer


def _get_estimator_class(class_name: str):
    """
    Lazily import an estimator class by its name.

    The framework modules (e.g. ``tabmini.estimators.AutoGluon``) import heavy third-party
    packages (autogluon, tabpfn, ...) at module level and some of them even download models
    during construction. Importing them eagerly would make ``import tabmini`` fail unless
    every framework is installed. By deferring the import to construction time, only the
    frameworks that are actually selected need to be installed.
    """
    module = importlib.import_module(f"tabmini.estimators.{class_name}")
    return getattr(module, class_name)


_SEED = 42

# These are the methods that are not threadsafe. They will be run with n_jobs=1.
# If your method is not threadsafe, add it to this set.
_NON_THREADSAFE_METHODS = frozenset({
    "autogluon",
})

# These are the minimum time limits for each method. If the time limit is less than this value, 
# the method will be skipped.
_MINIMUM_TIME_LIMITS = {
    "autogluon": 10,
}

# This is where the scikit-learn compatible estimators are registered for use as a classifier.
# The lambdas receive (base_path, time_limit, device, seed, kwargs).
# The framework classes are imported lazily (see _get_estimator_class), so an estimator is
# only imported and instantiated when it is actually selected for generating a baseline.
_ESTIMATORS: dict[str, Callable[[Path, int, str, int, dict], BaseEstimator]] = {
    "AutoGluon": lambda base_path, time_limit, _, seed, kwargs: _get_estimator_class("AutoGluon")(
        path=base_path / "autogluon",
        time_limit=time_limit,
        seed=seed,
        kwargs=kwargs
    ),
    "AutoPrognosis": lambda base_path, time_limit, _, seed, kwargs: _get_estimator_class("AutoPrognosis")(
        path=base_path / "autoprognosis",
        time_limit=time_limit,
        seed=seed,
        kwargs=kwargs
    ),
    "TabPFN": lambda base_path, time_limit, device, seed, kwargs: _get_estimator_class("TabPFN")(
        path=base_path / "tabpfn",
        time_limit=time_limit,
        seed=seed,
        device=device,
        kwargs=kwargs
    ),
    "HyperFast": lambda base_path, time_limit, device, seed, kwargs: _get_estimator_class("HyperFast")(
        path=base_path / "hyperfast",
        time_limit=time_limit,
        seed=seed,
        device=device,
        kwargs=kwargs
    ),
    "LightGBM": lambda base_path, time_limit, _, seed, kwargs: _get_estimator_class("LightGBM")(
        path=base_path / "lightgbm",
        time_limit=time_limit,
        seed=seed,
        kwargs=kwargs
    ),
    "XGBoost": lambda base_path, time_limit, _, seed, kwargs: _get_estimator_class("XGBoost")(
        path=base_path / "xgboost",
        time_limit=time_limit,
        seed=seed,
        kwargs=kwargs
    ),
    "CatBoost": lambda base_path, time_limit, device, seed, kwargs: _get_estimator_class("CatBoost")(
        path=base_path / "catboost",
        time_limit=time_limit,
        seed=seed,
        device=device,
        kwargs=kwargs
    ),

}


def is_valid_time_limit(method_name: str, time_limit: int) -> bool:
    return time_limit >= _MINIMUM_TIME_LIMITS.get(method_name, 0)


def is_threadsafe(method_name: str) -> bool:
    return method_name.lower().strip() not in [m.lower().strip() for m in _NON_THREADSAFE_METHODS]


def required_response_methods(scoring: str) -> list[str]:
    """
    The response methods a scorer requires from an estimator (at least one must exist).

    Uses sklearn's private ``_response_method`` attribute (present in scikit-learn 1.4.x):
    e.g. ``accuracy``/``f1`` need ``predict``, ``neg_log_loss`` needs ``predict_proba``,
    and ``roc_auc`` accepts ``decision_function`` or ``predict_proba``. When the attribute
    is unavailable (other sklearn versions), fall back to the conservative requirement
    that the estimator provides both ``predict`` and ``predict_proba``.
    """
    scorer = get_scorer(scoring)
    response_method = getattr(scorer, "_response_method", None)
    if response_method is None:
        return ["predict", "predict_proba"]
    return [response_method] if isinstance(response_method, str) else list(response_method)


def is_sklearn_compatible(estimator: BaseEstimator, scoring: str) -> bool:
    """
    Whether the estimator can be scored with the given scoring method.

    The estimator must implement ``fit`` plus at least one of the response methods the
    scorer requires (see :func:`required_response_methods`).
    """
    return hasattr(estimator, "fit") and any(
        hasattr(estimator, method) for method in required_response_methods(scoring)
    )


def get_available_methods() -> frozenset[str]:
    return frozenset(_ESTIMATORS.keys())


def get_estimators_with(
        base_path: Path,
        time_limit: int,
        device: str,
        kwargs_per_classifier: dict[str, dict],
        seed: int = _SEED,
        methods: set[str] | None = None
) -> dict[str, BaseEstimator]:
    """
    Instantiate the registered estimators.

    If ``methods`` is given, only the estimators whose name is contained in ``methods`` are
    imported and instantiated. This matters because importing or constructing an estimator
    can be expensive (e.g. HyperFast's construction downloads its model, and TabPFN
    performs an authenticated hosted-API preflight) and can fail if the corresponding
    framework is not installed. Passing ``None`` instantiates all estimators.
    """
    if kwargs_per_classifier is None:
        kwargs_per_classifier = {}

    if methods is not None:
        methods = {method.lower().strip() for method in methods}

    # Lower and strip the method names in the kwargs dictionary
    kwargs_per_classifier = {
        method_name.lower().strip(): values
        for method_name, values in kwargs_per_classifier.items()
    }

    # Instantiate the estimators
    estimators = {}
    for estimator_name, estimator_constructor in _ESTIMATORS.items():
        estimator_name = estimator_name.lower().strip()
        if methods is not None and estimator_name not in methods:
            continue
        kwargs = kwargs_per_classifier.get(estimator_name, {})

        estimators[estimator_name] = estimator_constructor(base_path, time_limit, device, seed, kwargs)

    return estimators
