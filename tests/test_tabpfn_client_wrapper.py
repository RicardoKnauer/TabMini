import importlib
import sys
import types
from contextlib import contextmanager

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression


class _FakeClientClassifier:
    """Stand-in for tabpfn_client.TabPFNClassifier.

    Records the ``(version, overrides)`` passed to
    ``create_default_for_version`` in the class-level ``created`` list;
    ``fit``/``predict``/``predict_proba`` mimic the client's
    sklearn-style API.
    """

    created = []

    @classmethod
    def create_default_for_version(cls, version, **overrides):
        cls.created.append((version, dict(overrides)))
        return cls()

    def fit(self, X, y):
        self.is_fitted_ = True
        return self

    def predict(self, X):
        return np.zeros(len(X), dtype=int)

    def predict_proba(self, X):
        return np.tile([0.5, 0.5], (len(X), 1))


class _FakeModelVersion:
    """Stand-in for tabpfn_client.constants.ModelVersion (a str-enum)."""

    V4 = "v4"
    V3_5 = "v3.5"


@contextmanager
def _stubbed_client():
    """Install a fake ``tabpfn_client`` (+ ``constants`` submodule) in
    ``sys.modules`` and freshly import ``tabmini.estimators.TabPFN``.

    The stub is installed unconditionally (see module docstring) and both
    ``sys.modules`` entries are restored on teardown, so the rest of the
    test session sees whatever was there before.
    """
    saved_pkg = sys.modules.get("tabpfn_client")
    saved_constants = sys.modules.get("tabpfn_client.constants")
    saved_wrapper = sys.modules.get("tabmini.estimators.TabPFN")

    stub = types.ModuleType("tabpfn_client")
    stub.TabPFNClassifier = _FakeClientClassifier
    stub.init = lambda: None  # default no-op; tests monkeypatch mod.init
    constants = types.ModuleType("tabpfn_client.constants")
    constants.ModelVersion = _FakeModelVersion
    stub.constants = constants

    sys.modules["tabpfn_client"] = stub
    sys.modules["tabpfn_client.constants"] = constants
    try:
        sys.modules.pop("tabmini.estimators.TabPFN", None)
        yield importlib.import_module("tabmini.estimators.TabPFN")
    finally:
        for name, saved in (
            ("tabpfn_client", saved_pkg),
            ("tabpfn_client.constants", saved_constants),
            ("tabmini.estimators.TabPFN", saved_wrapper),
        ):
            if saved is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = saved


@pytest.fixture()
def client_mod():
    with _stubbed_client() as mod:
        yield mod


@pytest.fixture(autouse=True)
def _reset_fake_classifier():
    _FakeClientClassifier.created = []
    yield


@pytest.fixture()
def scorer():
    from tabmini.analysis import scorer as _scorer
    return _scorer


def _xy(n=20, p=3, seed=0):
    rs = np.random.RandomState(seed)
    X = rs.rand(n, p)
    y = (X[:, 0] > 0.5).astype(int)
    return X, y


def test_tabpfn_fit_pins_v4_by_default(client_mod, tmp_path):
    X, y = _xy()
    est = client_mod.TabPFN(path=tmp_path / "tabpfn")
    est.fit(X, y)
    assert _FakeClientClassifier.created[-1][0] == "v4"


def test_tabpfn_kwargs_override_model_version(client_mod, tmp_path):
    X, y = _xy()
    est = client_mod.TabPFN(path=tmp_path / "tabpfn",
                            kwargs={"model_path": "v3.5"})
    est.fit(X, y)
    version, overrides = _FakeClientClassifier.created[-1]
    assert version == "v3.5"
    assert "model_path" not in overrides


def test_tabpfn_fit_maps_wrapper_params(client_mod, tmp_path):
    X, y = _xy()
    est = client_mod.TabPFN(path=tmp_path / "tabpfn",
                            n_ensemble_configurations=4, seed=7)
    est.fit(X, y)
    version, overrides = _FakeClientClassifier.created[-1]
    assert overrides["n_estimators"] == 4
    assert overrides["random_state"] == 7


def test_tabpfn_fit_default_ensemble_is_not_forced(client_mod, tmp_path):
    # The wrapper's default is to leave the ensemble size to the hosted
    # client/server: no n_estimators override is sent. (The legacy
    # local-model-era default of 32 was dropped on purpose.)
    X, y = _xy()
    est = client_mod.TabPFN(path=tmp_path / "tabpfn")
    est.fit(X, y)
    version, overrides = _FakeClientClassifier.created[-1]
    assert est.n_ensemble_configurations is None
    assert "n_estimators" not in overrides


def test_tabpfn_fit_without_token_raises(client_mod, tmp_path, monkeypatch):
    def no_token():
        raise RuntimeError("no access token: set TABPFN_TOKEN")

    monkeypatch.setattr(client_mod, "init", no_token)
    X, y = _xy()
    est = client_mod.TabPFN(path=tmp_path / "tabpfn")
    with pytest.raises(RuntimeError, match="TABPFN_TOKEN"):
        est.fit(X, y)
    assert _FakeClientClassifier.created == []


def test_tabpfn_prepare_preflight_is_idempotent(client_mod, tmp_path,
                                                 monkeypatch):
    calls = []
    monkeypatch.setattr(client_mod, "init", lambda: calls.append(1))
    est = client_mod.TabPFN(path=tmp_path / "tabpfn")
    est.prepare()
    assert len(calls) == 1
    est.prepare()
    assert len(calls) == 1


def test_tabpfn_prepare_without_token_raises(client_mod, tmp_path,
                                              monkeypatch):
    def no_token():
        raise RuntimeError("no access token: set TABPFN_TOKEN")

    monkeypatch.setattr(client_mod, "init", no_token)
    est = client_mod.TabPFN(path=tmp_path / "tabpfn")
    with pytest.raises(RuntimeError, match="TABPFN_TOKEN"):
        est.prepare()
    assert _FakeClientClassifier.created == []


def test_tabpfn_prepare_api_failure_raises(client_mod, tmp_path, monkeypatch):
    calls = []

    def down():
        calls.append(1)
        raise RuntimeError("priorlabs unreachable (test)")

    monkeypatch.setattr(client_mod, "init", down)
    est = client_mod.TabPFN(path=tmp_path / "tabpfn")
    with pytest.raises(RuntimeError, match="priorlabs unreachable"):
        est.prepare()
    with pytest.raises(RuntimeError, match="priorlabs unreachable"):
        est.prepare()  # a failure is NOT memoized: retry re-checks
    assert len(calls) == 2


def test_tabpfn_predict_proba_normalizes_dataframe(client_mod, tmp_path,
                                                    monkeypatch):
    def df_proba(self, X):
        return pd.DataFrame([[0.2, 0.8], [0.6, 0.4]])

    monkeypatch.setattr(_FakeClientClassifier, "predict_proba", df_proba)
    X, y = _xy(n=2, p=3)
    est = client_mod.TabPFN(path=tmp_path / "tabpfn")
    est.fit(X, y)
    proba = est.predict_proba(X)
    assert isinstance(proba, np.ndarray)
    assert proba.shape == (2, 2)
    np.testing.assert_allclose(proba, [[0.2, 0.8], [0.6, 0.4]])
    expected = np.log((proba[:, 1] + 1e-10) / (proba[:, 0] + 1e-10))
    np.testing.assert_allclose(est.decision_function(X), expected)


class _FastLR(LogisticRegression):
    def __init__(self, max_iter=200, random_state=0, **kwargs):
        super().__init__(max_iter=max_iter, random_state=random_state,
                         **kwargs)


def test_tabpfn_prepare_failure_is_nan_with_diagnostics(client_mod, scorer,
                                                         tmp_path,
                                                         monkeypatch):
    def down():
        raise RuntimeError("priorlabs unreachable (test)")

    monkeypatch.setattr(client_mod, "init", down)

    def fake_estimators(*args, **kwargs):
        return {
            "tabpfn": client_mod.TabPFN(path=tmp_path / "tabpfn"),
            "fine": _FastLR(),
        }

    rs = np.random.RandomState(0)
    X = rs.rand(60, 4)
    y = (X[:, 0] + 0.2 * X[:, 1] > 0.5).astype(int)

    monkeypatch.setattr(scorer, "get_estimators_with", fake_estimators)
    diagnostics = []
    results = scorer._get_train_and_test_score_per_estimator_on(
        X, y, working_dir=tmp_path, cv=2, scoring="roc_auc", time_limit=60,
        methods={"tabpfn", "fine"}, device="cpu", n_jobs=-1,
        kwargs_per_classifier={}, diagnostics=diagnostics, dataset_name="ds",
    )
    assert np.isnan(results["tabpfn"][0]) and np.isnan(results["tabpfn"][1])
    assert np.isfinite(results["fine"][0]) and np.isfinite(results["fine"][1])
    prep_rows = [d for d in diagnostics if d[3] == "prep"]
    assert len(prep_rows) == 1
    assert prep_rows[0][0] == "ds"
    assert prep_rows[0][1:3] == ("baseline", "tabpfn")
    assert prep_rows[0][4] == "failed"
    assert "priorlabs unreachable" in prep_rows[0][5]
