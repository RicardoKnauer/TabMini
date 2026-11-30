import hashlib
import http.server
import os
import socket
import sys
import threading
import types
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from tabmini.estimators import _checkpoint

try:
    import torch
except ImportError:  # minimal environments without the framework stack
    torch = None

torch_required = pytest.mark.skipif(torch is None,
                                    reason="torch is not installed")


# --------------------------------------------------------------------------
# Local HTTP server for download tests
# --------------------------------------------------------------------------

@pytest.fixture()
def http_server():
    """A localhost HTTP server.

    Yields ``(port, ok_payload, routes, state)``. ``routes`` maps a request
    path to a spec dict — ``body`` (default ``b""``), ``status`` (default
    200), ``advertise`` (the Content-Length to advertise, default
    ``len(body)``), ``send`` (how many body bytes to actually write),
    ``no_cl`` (omit the Content-Length header), and ``close_after`` (drop the
    connection right after the body, simulating a server that dies
    mid-transfer) — so tests can register broken routes (truncated bodies,
    dropped connections) before the download. ``state["requests"]`` records
    every requested path.
    """
    payload = b"checkpoint-bytes-0123456789"
    routes = {
        "/ok.cpkt": {"body": payload},
        "/missing.cpkt": {"status": 404, "body": b"not found"},
        "/empty.cpkt": {"body": b""},
    }
    state = {"requests": []}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            spec = routes.get(self.path, {"status": 404, "body": b"nope"})
            body = spec.get("body", b"")
            state["requests"].append(self.path)
            self.send_response(spec.get("status", 200))
            if not spec.get("no_cl"):
                self.send_header("Content-Length",
                                 str(spec.get("advertise", len(body))))
            self.end_headers()
            self.wfile.write(body[:spec.get("send", len(body))])
            if spec.get("close_after"):
                self.close_connection = True

        def log_message(self, *args):
            pass

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield port, payload, routes, state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_download_reuses_existing_file_without_network(http_server, tmp_path, monkeypatch):
    port, _, _, _ = http_server
    dest = tmp_path / "sub" / "model.cpkt"
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"already-there")

    def boom(*args, **kwargs):
        raise AssertionError("network must not be touched when the file exists")

    monkeypatch.setattr(_checkpoint.urllib.request, "urlopen", boom)
    got = _checkpoint.download_checkpoint(f"http://127.0.0.1:{port}/ok.cpkt", dest)
    assert got == dest
    assert dest.read_bytes() == b"already-there"


def test_download_success_is_atomic_and_complete(http_server, tmp_path):
    port, payload, _, _ = http_server
    dest = tmp_path / "deep" / "dir" / "model.cpkt"
    got = _checkpoint.download_checkpoint(f"http://127.0.0.1:{port}/ok.cpkt", dest)
    assert got == dest
    assert dest.read_bytes() == payload
    assert not [p for p in dest.parent.iterdir() if p.name.endswith(".part")]


def test_download_404_raises_clearly_and_leaves_no_file(http_server, tmp_path):
    port, _, _, _ = http_server
    dest = tmp_path / "model.cpkt"
    with pytest.raises(RuntimeError, match="HTTP 404"):
        _checkpoint.download_checkpoint(f"http://127.0.0.1:{port}/missing.cpkt", dest)
    assert not dest.exists()
    assert not [p for p in dest.parent.iterdir() if p.name.endswith(".part")]


def test_download_empty_response_raises(http_server, tmp_path):
    port, _, _, _ = http_server
    dest = tmp_path / "model.cpkt"
    with pytest.raises(RuntimeError, match="empty response"):
        _checkpoint.download_checkpoint(f"http://127.0.0.1:{port}/empty.cpkt", dest)
    assert not dest.exists()


def test_download_network_failure_raises(tmp_path):
    # Port 1 on loopback is not listening: a fast, deterministic network error.
    with pytest.raises(RuntimeError, match="network error"):
        _checkpoint.download_checkpoint("http://127.0.0.1:1/model.cpkt",
                                        tmp_path / "model.cpkt")
    assert not (tmp_path / "model.cpkt").exists()


def test_download_non_writable_dir_raises(tmp_path):
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("running as root: permission bits are ineffective")
    ro = tmp_path / "ro"
    ro.mkdir()
    ro.chmod(0o555)
    try:
        with pytest.raises(RuntimeError):
            _checkpoint.download_checkpoint("http://127.0.0.1:1/model.cpkt",
                                            ro / "model.cpkt")
        assert not (ro / "model.cpkt").exists()
        assert not (ro / "model.cpkt.part").exists()
    finally:
        ro.chmod(0o755)


# --------------------------------------------------------------------------
# Truncated / corrupt downloads are rejected; a corrupt cache recovers with
# exactly one controlled re-download
# --------------------------------------------------------------------------

def test_download_rejects_truncated_response(http_server, tmp_path):
    """Truncated download: the response ends before the advertised
    Content-Length without raising — the short body must not be committed."""
    port, _, routes, _ = http_server
    routes["/trunc.cpkt"] = {"body": b"seven-byt", "advertise": 100,
                             "close_after": True}
    dest = tmp_path / "model.cpkt"
    with pytest.raises(RuntimeError, match="truncated"):
        _checkpoint.download_checkpoint(f"http://127.0.0.1:{port}/trunc.cpkt", dest)
    assert not dest.exists()
    assert not [p for p in dest.parent.iterdir() if p.name.endswith(".part")]


def test_download_rejects_early_disconnect(http_server, tmp_path):
    port, _, routes, _ = http_server
    routes["/drop.cpkt"] = {"body": b"x" * 100, "advertise": 1000,
                            "close_after": True}
    dest = tmp_path / "model.cpkt"
    with pytest.raises(RuntimeError, match="truncated"):
        _checkpoint.download_checkpoint(f"http://127.0.0.1:{port}/drop.cpkt", dest)
    assert not dest.exists()


def test_download_accepts_response_without_content_length(http_server, tmp_path):
    port, _, routes, _ = http_server
    body = b"no-cl-payload-0123456789ab"
    routes["/nokl.cpkt"] = {"body": body, "no_cl": True}
    dest = tmp_path / "model.cpkt"
    got = _checkpoint.download_checkpoint(f"http://127.0.0.1:{port}/nokl.cpkt", dest)
    assert got == dest
    assert dest.read_bytes() == body


def test_download_rejects_sha256_mismatch(http_server, tmp_path):
    port, payload, _, _ = http_server
    dest = tmp_path / "model.cpkt"
    with pytest.raises(RuntimeError, match="sha256"):
        _checkpoint.download_checkpoint(
            f"http://127.0.0.1:{port}/ok.cpkt", dest, expected_sha256="0" * 64)
    assert not dest.exists()


def test_download_accepts_matching_sha256(http_server, tmp_path):
    port, payload, _, _ = http_server
    dest = tmp_path / "model.cpkt"
    got = _checkpoint.download_checkpoint(
        f"http://127.0.0.1:{port}/ok.cpkt", dest,
        expected_sha256=hashlib.sha256(payload).hexdigest())
    assert got == dest
    assert dest.read_bytes() == payload


def test_corrupt_cache_is_re_downloaded_once(http_server, tmp_path):
    port, payload, _, state = http_server
    expected = hashlib.sha256(payload).hexdigest()
    dest = tmp_path / "model.cpkt"
    dest.write_bytes(b"corrupt-cache-entry")
    got = _checkpoint.download_checkpoint(f"http://127.0.0.1:{port}/ok.cpkt",
                                          dest, expected_sha256=expected)
    assert got == dest
    assert dest.read_bytes() == payload
    assert state["requests"].count("/ok.cpkt") == 1
    # A second call reuses the now-valid file: no further network I/O.
    _checkpoint.download_checkpoint(f"http://127.0.0.1:{port}/ok.cpkt", dest,
                                    expected_sha256=expected)
    assert state["requests"].count("/ok.cpkt") == 1


def test_corrupt_cache_survives_failed_re_download(http_server, tmp_path):
    port, _, _, state = http_server
    dest = tmp_path / "model.cpkt"
    dest.write_bytes(b"corrupt-but-untouched")
    with pytest.raises(RuntimeError, match="HTTP 404"):
        _checkpoint.download_checkpoint(
            f"http://127.0.0.1:{port}/missing.cpkt", dest,
            expected_sha256="0" * 64)
    # A failed re-download must never replace the old file with garbage,
    # and exactly one attempt is made (no retry loop).
    assert dest.read_bytes() == b"corrupt-but-untouched"
    assert state["requests"].count("/missing.cpkt") == 1


def test_valid_cache_never_hits_the_network(http_server, tmp_path):
    port, payload, _, state = http_server
    dest = tmp_path / "model.cpkt"
    dest.write_bytes(payload)
    got = _checkpoint.download_checkpoint(
        f"http://127.0.0.1:{port}/ok.cpkt", dest,
        expected_sha256=hashlib.sha256(payload).hexdigest())
    assert got == dest
    assert state["requests"] == []


def test_concurrent_downloads_share_cache_safely(http_server, tmp_path):
    """Two (here: four) concurrent downloads to the same fresh destination
    must not clobber each other's temp files, and the final file must be
    the complete payload."""
    port, payload, _, _ = http_server
    expected = hashlib.sha256(payload).hexdigest()
    dest = tmp_path / "model.cpkt"
    errors = []

    def worker():
        try:
            _checkpoint.download_checkpoint(
                f"http://127.0.0.1:{port}/ok.cpkt", dest,
                expected_sha256=expected)
        except Exception as e:  # noqa: BLE001 - reported via `errors`
            errors.append(e)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert not errors
    assert dest.read_bytes() == payload
    assert not [p for p in dest.parent.iterdir() if p.name.endswith(".part")]


# --------------------------------------------------------------------------
# Framework stubs (used only when the real packages are not installed)
# --------------------------------------------------------------------------

class _FakeTabPNFClassifier:
    def __init__(self, **params):
        self.params = params

    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        return np.tile([0.5, 0.5], (len(X), 1))

    def predict(self, X):
        return np.zeros(len(X), dtype=int)


class _FakeHyperFastClassifier:
    _model_cache = {}

    def __init__(self, **params):
        self.params = params

    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        return np.tile([0.5, 0.5], (len(X), 1))


@contextmanager
def _stubbed_wrapper(pkg_name, attr, cls, module_name):
    """Context manager: bind the wrapper module to a stubbed framework class.

    The stub is installed unconditionally (see module docstring) and both
    ``sys.modules`` entries are restored on teardown, so the rest of the
    test session sees whatever was there before.
    """
    saved_pkg = sys.modules.get(pkg_name)
    saved_wrapper = sys.modules.get(module_name)
    stub = types.ModuleType(pkg_name)
    setattr(stub, attr, cls)
    sys.modules[pkg_name] = stub
    try:
        sys.modules.pop(module_name, None)
        import importlib
        yield importlib.import_module(module_name)
    finally:
        if saved_pkg is None:
            sys.modules.pop(pkg_name, None)
        else:
            sys.modules[pkg_name] = saved_pkg
        if saved_wrapper is None:
            sys.modules.pop(module_name, None)
        else:
            sys.modules[module_name] = saved_wrapper


class _FakeHFModel:
    """Stand-in for hyperfast.model.HyperFast: the wrapper's prewarm builds
    one from the library config and stores it in the classifier's cache."""

    def __init__(self, cfg):
        self.cfg = cfg

    def to(self, device):
        return self

    def eval(self):
        return self


@pytest.fixture(scope="module")
def tabpfn_mod():
    with _stubbed_wrapper("tabpfn", "TabPFNClassifier", _FakeTabPNFClassifier,
                          "tabmini.estimators.TabPFN") as mod:
        yield mod


@pytest.fixture(scope="module")
def hyperfast_mod():
    with _stubbed_wrapper("hyperfast", "HyperFastClassifier", _FakeHyperFastClassifier,
                          "tabmini.estimators.HyperFast") as mod:
        # The prewarm imports hyperfast.model / hyperfast.config; register
        # stand-in submodules (in sys.modules, as `from x.y import z`
        # requires) and remember anything that was there before.
        saved = {name: sys.modules.get(name)
                 for name in ("hyperfast.model", "hyperfast.config")}
        stub_model = types.ModuleType("hyperfast.model")
        stub_model.HyperFast = _FakeHFModel
        stub_config = types.ModuleType("hyperfast.config")
        stub_config.config = {"n_dims": 4, "max_categories": 1}
        sys.modules["hyperfast.model"] = stub_model
        sys.modules["hyperfast.config"] = stub_config
        sys.modules["hyperfast"].model = stub_model
        sys.modules["hyperfast"].config = stub_config
        # The wrapper's prewarm would run the real checkpoint loaders on
        # these tests' fake 4-byte checkpoint files; stand both in for the
        # duration of the module. The dedicated prewarm test re-patches
        # them (function scope) to observe the calls.
        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr(mod, "load_torch_checkpoint", lambda p: {})
        monkeypatch.setattr(mod, "shared_aware_load_state_dict",
                            lambda m, sd: None)
        try:
            yield mod
        finally:
            monkeypatch.undo()
            for name, value in saved.items():
                if value is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = value


def _small_data():
    rs = np.random.RandomState(0)
    X = rs.rand(20, 3)
    y = (X[:, 0] > 0.5).astype(int)
    return X, y


# --------------------------------------------------------------------------
# TabPFN wrapper
# --------------------------------------------------------------------------

def test_tabpfn_checkpoint_path_layout(tabpfn_mod, tmp_path):
    est = tabpfn_mod.TabPFN(path=tmp_path / "tabpfn")
    assert est.checkpoint_path() == (
        tmp_path / "tabpfn" / "models_diff"
        / "prior_diff_real_checkpoint_n_0_epoch_42.cpkt"
    )


def test_tabpfn_prepare_reuses_existing_file(tabpfn_mod, tmp_path, monkeypatch):
    est = tabpfn_mod.TabPFN(path=tmp_path / "tabpfn")
    ckpt = est.checkpoint_path()
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"ckpt")
    # Present the fake file as the trusted cache: the hash gate must be
    # satisfied for the reuse (no network) branch to apply.
    monkeypatch.setattr(tabpfn_mod, "_TABPFN_CHECKPOINT_SHA256",
                        hashlib.sha256(b"ckpt").hexdigest())

    def boom(*args, **kwargs):
        raise AssertionError("network must not be touched when the file exists")

    monkeypatch.setattr(tabpfn_mod, "download_checkpoint", boom)
    assert est.prepare() == ckpt
    assert ckpt.read_bytes() == b"ckpt"


def test_tabpfn_fit_uses_prepared_checkpoint_and_seed(tabpfn_mod, tmp_path,
                                                      monkeypatch):
    est = tabpfn_mod.TabPFN(path=tmp_path / "tabpfn", seed=7)
    ckpt = est.checkpoint_path()
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"ckpt")
    monkeypatch.setattr(tabpfn_mod, "_TABPFN_CHECKPOINT_SHA256",
                        hashlib.sha256(b"ckpt").hexdigest())
    X, y = _small_data()
    est.fit(X, y)
    params = est.predictor.params
    assert str(params["base_path"]) == str(tmp_path / "tabpfn")
    assert params["seed"] == 7
    # The file the library would look for (and download without a status
    # check if missing) is in place, so the library's download branch is
    # dead.
    assert (Path(params["base_path"]) / "models_diff"
            / "prior_diff_real_checkpoint_n_0_epoch_42.cpkt").is_file()


def test_tabpfn_fit_without_checkpoint_preares_first(tabpfn_mod, tmp_path, monkeypatch):
    est = tabpfn_mod.TabPFN(path=tmp_path / "tabpfn")
    assert not est.checkpoint_path().exists()

    calls = []

    def fake_download(url, dest, **kwargs):
        calls.append((url, dest))
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"ckpt")
        return dest

    monkeypatch.setattr(tabpfn_mod, "download_checkpoint", fake_download)
    X, y = _small_data()
    est.fit(X, y)
    assert len(calls) == 1
    url, dest = calls[0]
    assert "v1.0.0" in url  # the 0.1.11 pinned-tag URL, not the dead 0.1.10 one
    assert Path(dest) == est.checkpoint_path()


def test_tabpfn_prepare_recovers_corrupt_cache(tabpfn_mod, http_server, tmp_path,
                                               monkeypatch):
    """A corrupt cached checkpoint (hash mismatch) triggers exactly one
    controlled re-download; the cache is replaced only by verified bytes."""
    port, payload, _, state = http_server
    est = tabpfn_mod.TabPFN(path=tmp_path / "tabpfn")
    ckpt = est.checkpoint_path()
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"corrupt-cache-entry")
    monkeypatch.setattr(tabpfn_mod, "_TABPFN_CHECKPOINT_SHA256",
                        hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(tabpfn_mod, "_TABPFN_CHECKPOINT_URL",
                        f"http://127.0.0.1:{port}/ok.cpkt")
    assert est.prepare() == ckpt
    assert ckpt.read_bytes() == payload
    assert state["requests"] == ["/ok.cpkt"]


# --------------------------------------------------------------------------
# HyperFast wrapper
# --------------------------------------------------------------------------

def test_hyperfast_checkpoint_path_layout(hyperfast_mod, tmp_path):
    est = hyperfast_mod.HyperFast(path=tmp_path / "hyperfast")
    assert est.checkpoint_path() == tmp_path / "hyperfast" / "hyperfast.ckpt"


def test_hyperfast_prepare_reuses_existing_file(hyperfast_mod, tmp_path, monkeypatch):
    est = hyperfast_mod.HyperFast(path=tmp_path / "hyperfast")
    ckpt = est.checkpoint_path()
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"ckpt")
    # Present the fake file as the trusted cache (hash gate).
    monkeypatch.setattr(hyperfast_mod, "_HYPERFAST_CHECKPOINT_SHA256",
                        hashlib.sha256(b"ckpt").hexdigest())

    def boom(*args, **kwargs):
        raise AssertionError("network must not be touched when the file exists")

    monkeypatch.setattr(hyperfast_mod, "download_checkpoint", boom)
    assert est.prepare() == ckpt


def test_hyperfast_fit_passes_file_path_and_seed(hyperfast_mod, tmp_path,
                                                 monkeypatch):
    est = hyperfast_mod.HyperFast(path=tmp_path / "hyperfast", seed=7,
                                  n_ensemble_configurations=4)
    ckpt = est.checkpoint_path()
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"ckpt")
    monkeypatch.setattr(hyperfast_mod, "_HYPERFAST_CHECKPOINT_SHA256",
                        hashlib.sha256(b"ckpt").hexdigest())
    X, y = _small_data()
    est.fit(X, y)
    params = est.predictor.params
    # Regression: the old wrapper passed the *directory*, which made the
    # library skip its download and then torch.load() a directory.
    assert params["custom_path"] == str(ckpt)
    assert os.path.isfile(params["custom_path"])
    assert params["seed"] == 7
    assert params["n_ensemble"] == 4


def test_hyperfast_prepare_prefers_legacy_cwd_checkpoint(hyperfast_mod, tmp_path, monkeypatch):
    est = hyperfast_mod.HyperFast(path=tmp_path / "hf-model")
    assert not est.checkpoint_path().exists()

    legacy_cwd = tmp_path / "cwd"
    legacy_cwd.mkdir()
    legacy = legacy_cwd / "hyperfast.ckpt"
    legacy.write_bytes(b"legacy-ckpt")
    # Present the legacy file as the trusted cache (hash gate).
    monkeypatch.setattr(hyperfast_mod, "_HYPERFAST_CHECKPOINT_SHA256",
                        hashlib.sha256(b"legacy-ckpt").hexdigest())

    def boom(*args, **kwargs):
        raise AssertionError("must reuse the legacy cwd file, not download")

    monkeypatch.setattr(hyperfast_mod, "download_checkpoint", boom)
    monkeypatch.chdir(legacy_cwd)
    assert est.prepare() == legacy


def test_hyperfast_fit_without_checkpoint_preares_first(hyperfast_mod, tmp_path, monkeypatch,
                                                        tmp_path_factory):
    est = hyperfast_mod.HyperFast(path=tmp_path / "hf-model")
    assert not est.checkpoint_path().exists()
    # Ensure no legacy file in the cwd.
    monkeypatch.chdir(tmp_path_factory.mktemp("empty-cwd"))

    calls = []

    def fake_download(url, dest, **kwargs):
        calls.append((url, dest))
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"ckpt")
        return dest

    monkeypatch.setattr(hyperfast_mod, "download_checkpoint", fake_download)
    X, y = _small_data()
    est.fit(X, y)
    assert len(calls) == 1
    url, dest = calls[0]
    assert url == "https://figshare.com/ndownloader/files/43484094"
    assert Path(dest) == est.checkpoint_path()


def test_hyperfast_prepare_recovers_corrupt_cache(hyperfast_mod, http_server,
                                                  tmp_path, monkeypatch):
    """A corrupt cached checkpoint (hash mismatch) triggers exactly one
    controlled re-download; the cache is replaced only by verified bytes."""
    port, payload, _, state = http_server
    est = hyperfast_mod.HyperFast(path=tmp_path / "hf")
    ckpt = est.checkpoint_path()
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"corrupt-cache-entry")
    monkeypatch.setattr(hyperfast_mod, "_HYPERFAST_CHECKPOINT_SHA256",
                        hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(hyperfast_mod, "_HYPERFAST_CHECKPOINT_URL",
                        f"http://127.0.0.1:{port}/ok.cpkt")
    assert est.prepare() == ckpt
    assert ckpt.read_bytes() == payload
    assert state["requests"] == ["/ok.cpkt"]


def test_hyperfast_prepare_failed_re_download_keeps_corrupt_file(hyperfast_mod,
                                                                 http_server,
                                                                 tmp_path,
                                                                 monkeypatch):
    """A failed re-download never replaces the corrupt cache with garbage
    and is attempted exactly once (no retry loop)."""
    port, _, _, state = http_server
    est = hyperfast_mod.HyperFast(path=tmp_path / "hf")
    ckpt = est.checkpoint_path()
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"corrupt-cache-entry")
    monkeypatch.setattr(hyperfast_mod, "_HYPERFAST_CHECKPOINT_SHA256", "0" * 64)
    monkeypatch.setattr(hyperfast_mod, "_HYPERFAST_CHECKPOINT_URL",
                        f"http://127.0.0.1:{port}/missing.cpkt")
    with pytest.raises(RuntimeError):
        est.prepare()
    assert ckpt.read_bytes() == b"corrupt-cache-entry"
    assert state["requests"] == ["/missing.cpkt"]


# --------------------------------------------------------------------------
# Scorer integration: prepare() failure -> NaN + diagnostics, run continues
# --------------------------------------------------------------------------

class _FastLR(LogisticRegression):
    def __init__(self, max_iter=200, random_state=0, **kwargs):
        super().__init__(max_iter=max_iter, random_state=random_state, **kwargs)


def _fast_lr():
    return _FastLR()


class BrokenPrep(_FastLR):
    """A baseline whose model-preparation stage fails (e.g. dead download)."""

    def prepare(self):
        raise RuntimeError("figshare unreachable (test)")


@pytest.fixture(scope="module")
def scorer():
    from tabmini.analysis import scorer as _scorer
    return _scorer


def test_baseline_prepare_failure_is_nan_others_still_run(scorer, tmp_path, monkeypatch):
    rs = np.random.RandomState(0)
    X = rs.rand(60, 4)
    y = (X[:, 0] + 0.2 * X[:, 1] > 0.5).astype(int)

    def fake_estimators(*args, **kwargs):
        return {"broken": BrokenPrep(), "fine": _fast_lr()}

    monkeypatch.setattr(scorer, "get_estimators_with", fake_estimators)
    diagnostics = []
    results = scorer._get_train_and_test_score_per_estimator_on(
        X, y, working_dir=tmp_path, cv=2, scoring="roc_auc", time_limit=60,
        methods={"broken", "fine"}, device="cpu", n_jobs=-1,
        kwargs_per_classifier={}, diagnostics=diagnostics, dataset_name="ds",
    )
    assert np.isnan(results["broken"][0]) and np.isnan(results["broken"][1])
    assert np.isfinite(results["fine"][0]) and np.isfinite(results["fine"][1])
    prep_rows = [d for d in diagnostics if d[3] == "prep"]
    assert len(prep_rows) == 1
    assert prep_rows[0][0] == "ds"
    assert prep_rows[0][1:3] == ("baseline", "broken")
    assert prep_rows[0][4] == "failed"
    assert "figshare unreachable" in prep_rows[0][5]


def test_subject_prepare_failure_is_all_nan_with_diagnostics(scorer, tmp_path):
    rs = np.random.RandomState(0)
    X = rs.rand(60, 4)
    y = (X[:, 0] + 0.2 * X[:, 1] > 0.5).astype(int)

    results = scorer.compare(
        "subject", BrokenPrep(), {"ds": (X, y)}, tmp_path,
        scoring_method="roc_auc", cv=2, time_limit=60,
        methods=set(), device="cpu", kwargs_per_classifier={},
    )
    assert np.isnan(results["ds"]["subject"][0])
    assert np.isnan(results["ds"]["subject"][1])
    diag = pd.read_csv(tmp_path / "score_diagnostics_60s.csv")
    prep_rows = diag[diag["fold"] == "prep"]
    assert len(prep_rows) == 1
    assert prep_rows.iloc[0]["scope"] == "subject"
    assert prep_rows.iloc[0]["status"] == "failed"
    # No best_params file: no fold completed with a usable score.
    assert not (tmp_path / "best_params_subject_ds_60s.csv").exists()


# --------------------------------------------------------------------------
# torch checkpoint loading: streaming read + shared-module-aware load
# --------------------------------------------------------------------------
# The official HyperFast checkpoint (saved by the authors) stores the shared
# middle-layer parameters of hyperfast's bundled model under every name path
# that reaches them (25 keys), while the installed model's
# named_parameters() deduplicates them (19 keys), so the library's own
# strict load_state_dict cannot load its own checkpoint on the pinned torch
# (2.0.x). These tests pin the wrapper's replacement: a streaming file
# loader and a shared-aware, duplicate-verifying, aliasing load.

if torch is not None:

    class _SharedModel(torch.nn.Module):
        """Registers one shared submodule under three name paths, like the
        hyperfast model's shared middle layers."""

        def __init__(self):
            super().__init__()
            self.shared = torch.nn.Linear(8, 8)
            self.a = torch.nn.Sequential(torch.nn.Linear(4, 8), self.shared)
            self.b = torch.nn.Sequential(self.shared, torch.nn.Linear(8, 4))


def _module_paths(module, prefix=""):
    yield prefix, module
    for name, child in module.named_children():
        yield from _module_paths(child, f"{prefix}{name}.")


def _all_parameter_paths(module):
    for prefix, mod in _module_paths(module):
        for pname, param in mod._parameters.items():
            if param is not None:
                yield f"{prefix}{pname}", param


def _duplicated_state_dict(model):
    """A checkpoint state dict that stores every parameter under every name
    path reaching it — the official HyperFast checkpoint's layout."""
    return {path: param.data.clone() for path, param in _all_parameter_paths(model)}


@torch_required
def test_shared_aware_load_maps_duplicates_to_shared_module():
    src = _SharedModel()
    sd = _duplicated_state_dict(src)
    # 6 unique parameters, the shared one stored 3 times -> 10 entries
    assert len(sd) == 10

    dst = _SharedModel()
    _checkpoint.shared_aware_load_state_dict(dst, sd)

    assert torch.equal(dst.shared.weight, src.shared.weight)
    assert torch.equal(dst.shared.bias, src.shared.bias)
    assert torch.equal(dst.a[0].weight, src.a[0].weight)
    assert torch.equal(dst.a[0].bias, src.a[0].bias)
    assert torch.equal(dst.b[1].weight, src.b[1].weight)
    assert torch.equal(dst.b[1].bias, src.b[1].bias)
    # the shared module is reachable (with the same values) under all paths
    assert torch.equal(dst.a[1].weight, src.shared.weight)
    assert torch.equal(dst.b[0].weight, src.shared.weight)


@torch_required
def test_load_torch_checkpoint_roundtrips_a_saved_state_dict(tmp_path):
    src = _SharedModel()
    sd = _duplicated_state_dict(src)
    ckpt = tmp_path / "shared.ckpt"
    # force the zip format (torch.save picks the legacy format for small
    # objects; the real checkpoints are zip)
    torch.save(sd, ckpt, _use_new_zipfile_serialization=True)

    loaded = _checkpoint.load_torch_checkpoint(ckpt)
    assert set(loaded) == set(sd)
    for key in sd:
        assert torch.equal(loaded[key], sd[key])

    dst = _SharedModel()
    _checkpoint.shared_aware_load_state_dict(dst, loaded)
    assert torch.equal(dst.shared.weight, src.shared.weight)
    assert torch.equal(dst.b[1].weight, src.b[1].weight)


@torch_required
def test_shared_aware_load_rejects_conflicting_duplicates():
    src = _SharedModel()
    sd = _duplicated_state_dict(src)
    sd["b.0.weight"] = sd["b.0.weight"].clone() + 1.0
    dst = _SharedModel()
    with pytest.raises(ValueError, match="different values"):
        _checkpoint.shared_aware_load_state_dict(dst, sd)


@torch_required
def test_shared_aware_load_rejects_unknown_key():
    src = _SharedModel()
    sd = _duplicated_state_dict(src)
    sd["zz.weight"] = torch.zeros(1)
    dst = _SharedModel()
    with pytest.raises(KeyError):
        _checkpoint.shared_aware_load_state_dict(dst, sd)


@torch_required
def test_shared_aware_load_requires_all_model_parameters():
    src = _SharedModel()
    sd = _duplicated_state_dict(src)
    del sd["b.1.weight"]
    dst = _SharedModel()
    with pytest.raises(KeyError, match="missing from checkpoint"):
        _checkpoint.shared_aware_load_state_dict(dst, sd)


@torch_required
def test_load_torch_checkpoint_rejects_non_zip(tmp_path):
    not_a_zip = tmp_path / "not_a_checkpoint"
    not_a_zip.write_bytes(b"definitely not a zip file")
    with pytest.raises(RuntimeError, match="not a zip-format"):
        _checkpoint.load_torch_checkpoint(not_a_zip)


def test_hyperfast_prepare_prewarms_library_cache(hyperfast_mod, tmp_path,
                                                  monkeypatch):
    # The module fixture registers stand-in hyperfast.model/.config
    # submodules and neutralizes the real checkpoint loaders; re-patch the
    # loaders (function scope) to observe the calls the prewarm makes.
    _FakeHyperFastClassifier._model_cache = {}
    loaded_paths = []
    monkeypatch.setattr(hyperfast_mod, "load_torch_checkpoint",
                        lambda p: loaded_paths.append(p) or {})
    monkeypatch.setattr(hyperfast_mod, "shared_aware_load_state_dict",
                        lambda m, sd: None)

    est = hyperfast_mod.HyperFast(path=tmp_path / "hyperfast")
    ckpt = est.checkpoint_path()
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"ckpt")
    # Present the fake file as the trusted cache (hash gate).
    monkeypatch.setattr(hyperfast_mod, "_HYPERFAST_CHECKPOINT_SHA256",
                        hashlib.sha256(b"ckpt").hexdigest())

    assert est.prepare() == ckpt
    assert loaded_paths == [ckpt]
    assert (str(ckpt), "cpu") in _FakeHyperFastClassifier._model_cache
    # the model's config follows the wrapper's kwargs (torch_pca default True)
    cached = _FakeHyperFastClassifier._model_cache[(str(ckpt), "cpu")]
    assert cached.cfg.torch_pca is True
    assert cached.cfg.nn_bias is False

    # idempotent: a second prepare is a cache hit, no second load
    est.prepare()
    assert loaded_paths == [ckpt]
