import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import get_scorer
from sklearn.model_selection import GridSearchCV
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

from tabmini.analysis import scorer
from tabmini.estimators import (
    XGBoost,
    is_sklearn_compatible,
    required_response_methods,
)
from tabmini.estimators.XGBoost import XGBoost as XGBoostWrapper


def _make_xy(n=100, p=6, seed=0):
    rs = np.random.RandomState(seed)
    X = rs.rand(n, p)
    y = (X[:, 0] + 0.3 * X[:, 1] > 0.6).astype(int)
    return X, y


class ProbaOnlyRandomForest(BaseEstimator, ClassifierMixin):
    """A probability-only classifier backed by a RandomForest.

    Deliberately exposes NO ``predict``: it models frameworks whose only
    usable output is a class-probability vector. With the scorer's
    sklearn-1.4 response-method rules it must therefore be scorable with
    ROC-AUC / neg-log-loss but not with accuracy / F1.
    """

    def __init__(self, n_estimators=16, seed=0):
        self.n_estimators = n_estimators
        self.seed = seed

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self.classes_ = np.unique(y)
        self._rf = RandomForestClassifier(
            n_estimators=self.n_estimators, random_state=self.seed
        ).fit(X, y)
        return self

    def predict_proba(self, X):
        check_is_fitted(self)
        X = check_array(X)
        return self._rf.predict_proba(X)

    # no predict() on purpose


class PredictOnlyDummy(BaseEstimator, ClassifierMixin):
    """Label-only estimator (predict, no predict_proba) — the mirror case."""

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self.classes_ = np.unique(y)
        self._rf = RandomForestClassifier(n_estimators=8, random_state=0).fit(X, y)
        return self

    def predict(self, X):
        check_is_fitted(self)
        X = check_array(X)
        return self._rf.predict(X)


# ---------------------------------------------------------------------------
# required response methods / compatibility matrix
# ---------------------------------------------------------------------------

def test_required_response_methods_match_sklearn_1_4():
    # sklearn 1.4 scorer response-method semantics the matrix is built on.
    assert set(required_response_methods("roc_auc")) == {
        "decision_function", "predict_proba"}
    assert required_response_methods("accuracy") == ["predict"]
    assert required_response_methods("f1") == ["predict"]
    assert required_response_methods("neg_log_loss") == ["predict_proba"]


def test_proba_only_estimator_compat_matrix():
    est = ProbaOnlyRandomForest()
    assert is_sklearn_compatible(est, "roc_auc")
    assert is_sklearn_compatible(est, "neg_log_loss")
    assert not is_sklearn_compatible(est, "accuracy")
    assert not is_sklearn_compatible(est, "f1")


def test_predict_only_estimator_compat_matrix():
    est = PredictOnlyDummy()
    assert is_sklearn_compatible(est, "accuracy")
    assert is_sklearn_compatible(est, "f1")
    assert not is_sklearn_compatible(est, "roc_auc")
    assert not is_sklearn_compatible(est, "neg_log_loss")


def test_wrapper_with_all_methods_is_compatible_with_every_scorer():
    est = XGBoostWrapper(path=None)  # hasattr check only; nothing is fitted
    for scoring in ["roc_auc", "accuracy", "f1", "neg_log_loss"]:
        assert is_sklearn_compatible(est, scoring), scoring


# ---------------------------------------------------------------------------
# end-to-end: proba-only subject through scorer.compare
# ---------------------------------------------------------------------------

def test_compare_rejects_proba_only_subject_for_accuracy(tmp_path):
    X, y = _make_xy()
    with pytest.raises(ValueError, match="not compatible with scoring 'accuracy'"):
        scorer.compare(
            "subject", ProbaOnlyRandomForest(), {"ds": (X, y)}, tmp_path,
            scoring_method="accuracy", cv=2, time_limit=60,
            methods=set(), device="cpu", kwargs_per_classifier={},
        )


def test_compare_scores_proba_only_subject_with_roc_auc(tmp_path):
    X, y = _make_xy()
    results = scorer.compare(
        "subject", ProbaOnlyRandomForest(n_estimators=8), {"ds": (X, y)}, tmp_path,
        scoring_method="roc_auc", cv=2, time_limit=120,
        methods={"xgboost"}, device="cpu", kwargs_per_classifier={},
    )
    assert "ds" in results
    subject = results["ds"]["subject"]
    baseline = results["ds"]["xgboost"]
    assert np.isfinite(subject[0]), f"subject must be scored, got {subject}"
    assert 0.0 <= subject[0] <= 1.0
    assert np.isfinite(baseline[0]), f"xgboost baseline must be scored, got {baseline}"
    # An untuned subject has no best_params_ -> no best-params file.
    assert not list(tmp_path.glob("best_params_*"))


# ---------------------------------------------------------------------------
# set_params / GridSearchCV candidates must change the fitted model
# ---------------------------------------------------------------------------

def test_xgboost_wrapper_default_fit_uses_baseline_defaults(tmp_path):
    X, y = _make_xy()
    est = XGBoostWrapper(path=tmp_path, time_limit=60, seed=1).fit(X, y)
    params = est.model.get_params()
    assert params["n_estimators"] == 2
    assert params["max_depth"] == 2
    assert params["learning_rate"] == 1
    assert params["objective"] == "binary:logistic"
    assert params["random_state"] == 1


def test_xgboost_wrapper_set_params_changes_fitted_model(tmp_path):
    X, y = _make_xy()
    est = XGBoostWrapper(path=tmp_path, time_limit=60, seed=1)
    est.set_params(kwargs={"n_estimators": 7, "max_depth": 4})
    est.fit(X, y)
    params = est.model.get_params()
    assert params["n_estimators"] == 7
    assert params["max_depth"] == 4
    # The fitted booster must actually contain the requested number of trees:
    # the candidate value was applied, not silently dropped.
    assert est.model.get_booster().num_boosted_rounds() == 7


def test_gridsearchcv_candidates_change_fitted_model(tmp_path):
    X, y = _make_xy()
    gs = GridSearchCV(
        XGBoostWrapper(path=tmp_path, time_limit=60, seed=1),
        {"kwargs": [{"n_estimators": 2}, {"n_estimators": 30}]},
        cv=2,
        scoring="roc_auc",
    )
    gs.fit(X, y)
    best_params = gs.best_estimator_.model.get_params()
    chosen = best_params["n_estimators"]
    assert chosen in (2, 30)
    # The winning candidate's value must be present in the fitted booster.
    assert gs.best_estimator_.model.get_booster().num_boosted_rounds() == chosen


def test_wrapper_clone_preserves_custom_kwargs(tmp_path):
    from sklearn.base import clone

    est = XGBoostWrapper(path=tmp_path, time_limit=60, seed=1,
                         kwargs={"n_estimators": 9})
    cloned = clone(est)
    assert cloned.kwargs == {"n_estimators": 9}
    # Cloning must not share the mutable default dict with the original.
    assert cloned.kwargs is not est.kwargs


# ---------------------------------------------------------------------------
# raw predict_proba / decision_function
# ---------------------------------------------------------------------------

def test_predict_proba_is_raw_and_consistent(tmp_path):
    X, y = _make_xy()
    est = XGBoostWrapper(path=tmp_path, time_limit=60, seed=1).fit(X, y)

    proba = est.predict_proba(X)
    raw = est.model.predict_proba(X)
    assert proba.shape == (len(X), 2)
    assert np.allclose(proba, raw), "wrapper must return the model's raw probabilities"
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert np.isfinite(proba).all()

    decision = est.decision_function(X)
    eps = 1e-10
    expected = np.log((raw[:, 1] + eps) / (raw[:, 0] + eps))
    assert np.allclose(decision, expected)
    # And the log-loss-style scorer can consume it directly.
    score = get_scorer("neg_log_loss")(est, X, y)
    assert np.isfinite(score)
