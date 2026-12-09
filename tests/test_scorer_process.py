import contextlib
import ctypes
import json
import multiprocessing
import os
import pickle
import signal
import struct
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler

from tabmini.analysis import scorer

REPO_ROOT = Path(__file__).resolve().parents[1]


def _pid_alive(pid: int) -> bool:
    """Whether ``pid`` refers to a living (non-zombie) process."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return False
    return stat.rsplit(")", 1)[1].split()[0] != "Z"


class _PosixJobProcess:
    """POSIX stand-in for ``scorer.JobProcess``: wraps a real subprocess
    started in its own process group, where killing the group is the
    analogue of closing a KILL_ON_JOB_CLOSE job (it kills the process and
    every descendant, worker alive or not).
    """

    def __init__(self, popen):
        self._popen = popen
        self.pid = popen.pid
        self.returncode = None

    def poll(self):
        self.returncode = self._popen.poll()
        return self.returncode

    def wait(self, timeout=None):
        self.returncode = self._popen.wait(timeout)
        return self.returncode

    def terminate_tree(self, timeout: float = 30.0) -> None:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(self.pid, signal.SIGKILL)
        with contextlib.suppress(Exception):
            self._popen.wait(timeout)


def _launch_real_worker_in_group(cmd):
    """Fake job launcher for tests on Linux: runs the real worker command
    in its own process group, so the stand-in job close (group kill)
    covers it exactly as the real one does."""
    return _PosixJobProcess(subprocess.Popen(cmd, preexec_fn=os.setsid))


@pytest.fixture(scope="module")
def data():
    rs = np.random.RandomState(0)
    X = rs.rand(60, 4)
    y = (X[:, 0] + 0.2 * X[:, 1] > 0.5).astype(int)
    return X, y


def fast_lr():
    return LogisticRegression(max_iter=200, random_state=0)


class Boom(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        raise ValueError("boom-test")

    def predict_proba(self, X):
        return np.tile([0.5, 0.5], (len(X), 1))


class Sleeper(ClassifierMixin, BaseEstimator):
    def __init__(self, sleep_seconds=30.0):
        self.sleep_seconds = sleep_seconds

    def fit(self, X, y):
        time.sleep(self.sleep_seconds)
        return self

    def predict_proba(self, X):
        return np.tile([0.5, 0.5], (len(X), 1))


def _grandchild_sleep(marker: str, seconds: float):
    Path(marker).write_text(str(os.getpid()))
    time.sleep(seconds)


class MpSpawner(ClassifierMixin, BaseEstimator):
    """Its fit spawns a non-daemon multiprocessing child, then hangs."""

    def __init__(self, marker, sleep_seconds=30.0, child_seconds=120.0):
        self.marker = marker
        self.sleep_seconds = sleep_seconds
        self.child_seconds = child_seconds

    def fit(self, X, y):
        ctx = multiprocessing.get_context("fork")
        p = ctx.Process(target=_grandchild_sleep, args=(self.marker, self.child_seconds))
        p.start()
        time.sleep(self.sleep_seconds)
        return self

    def predict_proba(self, X):
        return np.tile([0.5, 0.5], (len(X), 1))


class ShellSpawner(ClassifierMixin, BaseEstimator):
    """Its fit launches a long-running subprocess, then hangs."""

    def __init__(self, marker, sleep_seconds=30.0):
        self.marker = marker
        self.sleep_seconds = sleep_seconds

    def fit(self, X, y):
        self._proc = subprocess.Popen(
            ["sh", "-c", f"echo $$ > {self.marker}; sleep 120"])
        time.sleep(self.sleep_seconds)
        return self

    def predict_proba(self, X):
        return np.tile([0.5, 0.5], (len(X), 1))


class BigTuner(ClassifierMixin, BaseEstimator):
    """Completes fast but reports a large best_params_ (handoff stress)."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.best_params_ = {"big": "x" * (20 * 1024 * 1024), "C": 0.5}
        return self

    def predict_proba(self, X):
        return np.tile([0.5, 0.5], (len(X), 1))


class FlagSleeper(ClassifierMixin, BaseEstimator):
    """First fit: deletes the flag and hangs (gets killed); later fits: fast."""

    def __init__(self, flag):
        self.flag = flag

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        flag = Path(self.flag)
        if flag.exists():
            flag.unlink()
            time.sleep(60)
        return self

    def predict_proba(self, X):
        return np.tile([0.5, 0.5], (len(X), 1))


class FakeTuner(ClassifierMixin, BaseEstimator):
    """Stands in for a tuned estimator with tuple-valued best_params_."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.best_params_ = {"hidden_layer_sizes": (10, 20), "C": 0.5}
        return self

    def predict_proba(self, X):
        return np.tile([0.5, 0.5], (len(X), 1))


def test_normal_fold_ok(data):
    X, y = data
    payload, status, reason = scorer._run_fold_subprocess(
        fast_lr(), X[:40], y[:40], X[40:], y[40:], "roc_auc", 60)
    assert status == "ok", reason
    assert np.isfinite(payload["test_score"])
    assert np.isfinite(payload["train_score"])


def test_failed_fold_reports_reason(data):
    X, y = data
    payload, status, reason = scorer._run_fold_subprocess(
        Boom(), X[:40], y[:40], X[40:], y[40:], "roc_auc", 60)
    assert status == "failed"
    assert "boom-test" in reason


def test_deadline_kills_fold(data):
    X, y = data
    t0 = time.monotonic()
    payload, status, reason = scorer._run_fold_subprocess(
        Sleeper(sleep_seconds=60), X[:40], y[:40], X[40:], y[40:], "roc_auc", 2)
    elapsed = time.monotonic() - t0
    assert status == "timeout", reason
    assert payload is None
    # The kill must actually terminate the worker: the call cannot take the
    # full 60s sleep.
    assert elapsed < 30


def test_deadline_kills_mp_children(data, tmp_path):
    X, y = data
    marker = tmp_path / "grandchild.pid"
    t0 = time.monotonic()
    payload, status, reason = scorer._run_fold_subprocess(
        MpSpawner(str(marker), sleep_seconds=60, child_seconds=120),
        X[:40], y[:40], X[40:], y[40:], "roc_auc", 2)
    assert status == "timeout", reason
    assert time.monotonic() - t0 < 30
    # The estimator's own multiprocessing child must be dead with the tree.
    t_end = time.monotonic() + 5
    while not marker.exists() and time.monotonic() < t_end:
        time.sleep(0.05)
    assert marker.exists()
    pid = int(marker.read_text())
    time.sleep(1.0)
    assert not _pid_alive(pid)


def test_deadline_kills_subprocess_children(data, tmp_path):
    X, y = data
    marker = tmp_path / "subchild.pid"
    t0 = time.monotonic()
    payload, status, reason = scorer._run_fold_subprocess(
        ShellSpawner(str(marker), sleep_seconds=60),
        X[:40], y[:40], X[40:], y[40:], "roc_auc", 2)
    assert status == "timeout", reason
    assert time.monotonic() - t0 < 30
    t_end = time.monotonic() + 5
    while not marker.exists() and time.monotonic() < t_end:
        time.sleep(0.05)
    assert marker.exists()
    pid = int(marker.read_text())
    time.sleep(1.0)
    assert not _pid_alive(pid)


def test_large_payload_no_deadlock(data):
    X, y = data
    payload, status, reason = scorer._run_fold_subprocess(
        BigTuner(), X[:40], y[:40], X[40:], y[40:], "roc_auc", 60,
        collect_best_params=True)
    assert status == "ok", reason
    assert len(payload["best_params"]["big"]) == 20 * 1024 * 1024
    assert payload["best_params"]["C"] == 0.5


def test_inner_parallelism_works(data):
    """GridSearchCV with n_jobs=2 spawns loky workers inside the fold worker;
    a daemon worker cannot (CPython: daemons may not have children)."""
    X, y = data
    pipe = Pipeline([("sc", MinMaxScaler()), ("lr", fast_lr())])
    gs = GridSearchCV(pipe, {"lr__C": [0.1, 1.0]}, cv=2, scoring="roc_auc", n_jobs=2)
    payload, status, reason = scorer._run_fold_subprocess(
        gs, X[:40], y[:40], X[40:], y[40:], "roc_auc", 120, collect_best_params=True)
    assert status == "ok", reason
    assert payload["best_params"] is not None


def test_inner_parallelism_fold_does_not_absorb_exit_join_tax(data):
    """On joblib >= 1.6 a fork worker whose estimator used a loky pool does
    not exit promptly after writing its result — the interpreter shutdown hangs
    in loky's teardown. The parent used to wait a fixed 30 s for such a worker,
    taxing every parallel fold by 30 s and letting the fold's wall time exceed
    its per-fold deadline. The worker must reap itself once the result is on disk,
    and the parent may wait at most until the fold's deadline."""
    X, y = data
    pipe = Pipeline([("sc", MinMaxScaler()), ("lr", fast_lr())])
    gs = GridSearchCV(pipe, {"lr__C": [0.1, 1.0]}, cv=2, scoring="roc_auc", n_jobs=2)
    t0 = time.monotonic()
    payload, status, reason = scorer._run_fold_subprocess(
        gs, X[:40], y[:40], X[40:], y[40:], "roc_auc", 30, collect_best_params=False)
    elapsed = time.monotonic() - t0
    assert status == "ok", reason
    assert "test_score" in payload and "train_score" in payload
    # The fit itself takes well under a second. A 30 s worker-exit join tax
    # would push this to >= 30 s; 15 s leaves margin for a slow box.
    assert elapsed < 15, f"fold took {elapsed:.1f}s — a worker-exit join tax is back"


def test_later_folds_still_run_after_kill(data, tmp_path):
    X, y = data
    flag = tmp_path / "flag"
    flag.write_text("1")
    diagnostics = []
    test_folds, train_folds, _ = scorer._score_estimator_folds(
        FlagSleeper(str(flag)), X, y, 2, "roc_auc", 2,
        label="subject", scope="subject", diagnostics=diagnostics)
    assert np.isnan(test_folds[0])
    assert np.isnan(train_folds[0])
    assert np.isfinite(test_folds[1])
    assert [d[4] for d in diagnostics] == ["timeout", "ok"]
    assert "deadline" in diagnostics[0][5]


def test_best_params_persisted_as_single_row(data, tmp_path):
    X, y = data
    results = scorer.compare(
        "subject", FakeTuner(), {"ds": (X, y)}, tmp_path,
        scoring_method="roc_auc", cv=2, time_limit=60,
        methods=set(), device="cpu", kwargs_per_classifier={},
    )
    assert np.isfinite(results["ds"]["subject"][0])
    bp = pd.read_csv(tmp_path / "best_params_subject_ds_60s.csv")
    assert len(bp) == 1
    assert bp["C"].iloc[0] == 0.5
    assert json.loads(bp["hidden_layer_sizes"].iloc[0]) == [10, 20]
    diag = pd.read_csv(tmp_path / "score_diagnostics_60s.csv")
    assert list(diag["scope"]) == ["subject", "subject"]
    assert (diag["status"] == "ok").all()
    assert set(diag["method"]) == {"subject"}


def test_fold_runner_cli_contract(data, tmp_path):
    """The non-POSIX worker entry point must work as a standalone process."""
    X, y = data
    payload_path = tmp_path / "payload.pkl"
    result_path = tmp_path / "result.pkl"
    with open(payload_path, "wb") as f:
        pickle.dump({
            "estimator": fast_lr(),
            "X_tr": X[:40], "y_tr": y[:40], "X_te": X[40:], "y_te": y[40:],
            "scoring": "roc_auc",
            "collect_best_params": False,
        }, f)
    proc = subprocess.run(
        [sys.executable, "-m", "tabmini.analysis._fold_runner",
         str(payload_path), str(result_path)],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    with open(result_path, "rb") as f:
        payload = pickle.load(f)
    assert "error" not in payload
    assert np.isfinite(payload["test_score"])


# ---------------------------------------------------------------------------
# Process-tree cleanup must not depend on the worker's liveness
# ---------------------------------------------------------------------------


def _shielded_child(marker, seconds=60.0):
    """Fork target that ignores SIGTERM, records its pid, and sleeps."""
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    Path(marker).write_text(str(os.getpid()))
    time.sleep(seconds)


def _leader_with_shielded_child(marker, seconds=60.0):
    """Own-session target: spawns a SIGTERM-shielded child, then sleeps."""
    os.setsid()
    ctx = multiprocessing.get_context("fork")
    ctx.Process(target=_shielded_child, args=(marker,)).start()
    time.sleep(seconds)


class ShieldedSpawner(ClassifierMixin, BaseEstimator):
    """fit spawns a SIGTERM-shielded child, then hangs (the timeout path)."""

    def __init__(self, marker, sleep_seconds=60.0):
        self.marker = marker
        self.sleep_seconds = sleep_seconds

    def fit(self, X, y):
        ctx = multiprocessing.get_context("fork")
        ctx.Process(target=_shielded_child, args=(self.marker,)).start()
        time.sleep(self.sleep_seconds)
        return self

    def predict_proba(self, X):
        return np.tile([0.5, 0.5], (len(X), 1))


class ShieldedCrasher(ClassifierMixin, BaseEstimator):
    """fit spawns a SIGTERM-shielded child, then the worker crashes without
    writing any result (an unexpected worker exit)."""

    def __init__(self, marker):
        self.marker = marker

    def fit(self, X, y):
        ctx = multiprocessing.get_context("fork")
        ctx.Process(target=_shielded_child, args=(self.marker,)).start()
        t_end = time.monotonic() + 5
        while not Path(self.marker).exists() and time.monotonic() < t_end:
            time.sleep(0.05)
        os._exit(3)

    def predict_proba(self, X):
        return np.tile([0.5, 0.5], (len(X), 1))


def _assert_marker_child_dead(marker: Path):
    t_end = time.monotonic() + 5
    while not marker.exists() and time.monotonic() < t_end:
        time.sleep(0.05)
    assert marker.exists()
    pid = int(marker.read_text())
    time.sleep(1.0)
    assert not _pid_alive(pid), "a descendant that ignored SIGTERM survived the fold"


def test_timeout_escalates_sigkill_when_worker_dies_on_sigterm(data, tmp_path):
    """The SIGKILL escalation must fire while *any* group member remains —
    not only while the direct worker is still alive. Here the worker dies on
    SIGTERM while its child ignores it."""
    X, y = data
    marker = tmp_path / "shielded.pid"
    payload, status, reason = scorer._run_fold_subprocess(
        ShieldedSpawner(str(marker)), X[:40], y[:40], X[40:], y[40:], "roc_auc", 2)
    assert status == "timeout", reason
    _assert_marker_child_dead(marker)


def test_worker_crash_with_surviving_child_cleans_up(data, tmp_path):
    """An unexpected worker exit must not bypass tree cleanup —
    the SIGTERM-shielded child must still be terminated."""
    X, y = data
    marker = tmp_path / "shielded.pid"
    payload, status, reason = scorer._run_fold_subprocess(
        ShieldedCrasher(str(marker)), X[:40], y[:40], X[40:], y[40:], "roc_auc", 60)
    assert status == "failed", reason
    _assert_marker_child_dead(marker)


def test_kill_tree_on_terminated_group_harmless():
    """The cleanup must be a no-op on an already-terminated group and must
    never signal a group id that has no members (recycled-pid safety)."""
    ctx = multiprocessing.get_context("fork")
    proc = ctx.Process(target=time.sleep, args=(0.1,))
    proc.start()
    proc.join()  # fully terminated and reaped
    unrelated = subprocess.Popen(["sh", "-c", "sleep 5"], preexec_fn=os.setsid)
    try:
        scorer._kill_fork_tree(proc)  # must not raise
    finally:
        pass
    time.sleep(0.2)
    assert unrelated.poll() is None, "an unrelated process was killed"
    unrelated.kill()
    unrelated.wait()


def test_cleanup_active_folds_at_exit_kills_tree(tmp_path):
    """The atexit safety net must terminate a registered fold's whole tree —
    including a SIGTERM-shielded descendant — and clear the registry."""
    marker = tmp_path / "shielded.pid"
    ctx = multiprocessing.get_context("fork")
    proc = ctx.Process(target=_leader_with_shielded_child,
                       args=(str(marker), 60.0))
    proc.start()
    key = "manual fold"
    scorer._ACTIVE_FOLDS[key] = {"kind": "fork", "proc": proc, "pid": proc.pid}
    try:
        t_end = time.monotonic() + 5
        while not marker.exists() and time.monotonic() < t_end:
            time.sleep(0.05)
        assert marker.exists()
        scorer._cleanup_active_folds()
        time.sleep(0.5)
        assert not _pid_alive(int(marker.read_text()))
    finally:
        if proc.is_alive():
            proc.kill()
            proc.join()
    assert key not in scorer._ACTIVE_FOLDS


# ---------------------------------------------------------------------------
# Dataset identity in every diagnostic record
# ---------------------------------------------------------------------------


def test_diagnostics_identify_dataset(data, tmp_path):
    """The same method failing on the same fold of two datasets must yield
    two unambiguously attributable diagnostics rows (dataset column)."""
    X, y = data
    results = scorer.compare(
        "subject", Boom(), {"ds_a": (X, y), "ds_b": (X, y)}, tmp_path,
        scoring_method="roc_auc", cv=2, time_limit=60,
        methods=set(), device="cpu", kwargs_per_classifier={},
    )
    assert all(np.isnan(v[0]) for v in results["ds_a"].values())
    assert all(np.isnan(v[0]) for v in results["ds_b"].values())
    diag = pd.read_csv(tmp_path / "score_diagnostics_60s.csv")
    assert list(diag.columns) == ["dataset", "scope", "method", "fold", "status", "reason"]
    assert list(diag["dataset"]) == ["ds_a", "ds_a", "ds_b", "ds_b"]
    assert (diag["method"] == "subject").all()
    assert (diag["status"] == "failed").all()
    assert sorted(diag["fold"].tolist()) == [1, 1, 2, 2]


def test_skip_record_carries_dataset(data, tmp_path, monkeypatch):
    X, y = data
    monkeypatch.setattr(scorer, "is_valid_time_limit",
                        lambda method, limit: False)
    monkeypatch.setattr(scorer, "get_estimators_with",
                        lambda *a, **k: {"xgboost": fast_lr()})
    diagnostics = []
    results = scorer._get_train_and_test_score_per_estimator_on(
        X, y, working_dir=tmp_path, cv=2, scoring="roc_auc", time_limit=60,
        methods={"xgboost"}, device="cpu", n_jobs=-1,
        kwargs_per_classifier={}, diagnostics=diagnostics, dataset_name="ds",
    )
    assert np.isnan(results["xgboost"][0])
    assert len(diagnostics) == 1
    assert diagnostics[0] == ("ds", "baseline", "xgboost", "", "skipped",
                              "time limit below method minimum")


# ---------------------------------------------------------------------------
# Windows shutdown timeout after the result is a fold outcome
# ---------------------------------------------------------------------------


def test_windows_lingering_worker_after_result_is_timeout_not_crash(data, tmp_path, monkeypatch):
    """A worker that writes its result just before the deadline but does not
    shut down before it makes ``proc.wait(timeout=...)`` raise
    TimeoutExpired. The scorer must apply the deadline policy — close the
    job (tree kill), record a timeout — instead of letting the exception
    abort the whole comparison; subsequent folds must still run.

    Run against a real subprocess on Linux: the non-POSIX code path
    (``_run_fold_windows``) drives an ordinary interpreter; the job object
    is stood in by a private process group (killing the group is the POSIX
    analogue of closing a KILL_ON_JOB_CLOSE job).
    """
    X, y = data
    workdir = tmp_path / "foldwork"
    workdir.mkdir()

    lingering = {"v": True}
    real_popen = subprocess.Popen

    def fake_launch(cmd):
        # The fold-runner command takes payload, result and — with the
        # two-phase protocol — a ready-file argument. Relaunch the worker
        # as an inline script that fits, writes its result, and — while
        # lingering is set — delays shutdown past the deadline. (A written
        # result implies preparation is over, so no ready file is needed
        # here.)
        assert cmd[1:3] == ["-m", "tabmini.analysis._fold_runner"]
        payload, result = cmd[3], cmd[4]
        tail = "import time; time.sleep(30)" if lingering["v"] else "pass"
        script = (
            "import pickle\n"
            f"p = pickle.load(open({payload!r}, 'rb'))\n"
            "p['estimator'].fit(p['X_tr'], p['y_tr'])\n"
            "res = {'test_score': 0.9, 'train_score': 0.85, 'best_params': None}\n"
            f"with open({result!r}, 'wb') as f: pickle.dump(res, f)\n"
            f"{tail}\n"
        )
        return _PosixJobProcess(
            real_popen([sys.executable, "-c", script], preexec_fn=os.setsid))
    monkeypatch.setattr(scorer, "_launch_job_process", fake_launch)

    # Fold 1: result written, shutdown lingers past the deadline.
    t0 = time.monotonic()
    payload, status, reason = scorer._run_fold_windows(
        fast_lr(), X[:40], y[:40], X[40:], y[40:], "roc_auc", 2, False,
        workdir, workdir / "result1.pkl", workdir / "ready1.pkl", "fold1")
    assert status == "timeout", f"{status}: {reason}"
    assert payload is None
    assert "deadline" in reason
    # Bounded: the lingering 30 s sleep must not be absorbed by the call.
    assert time.monotonic() - t0 < 20

    # Fold 2: the next fold in the same style completes normally.
    lingering["v"] = False
    payload2, status2, reason2 = scorer._run_fold_windows(
        fast_lr(), X[:40], y[:40], X[40:], y[40:], "roc_auc", 2, False,
        workdir, workdir / "result2.pkl", workdir / "ready2.pkl", "fold2")
    assert status2 == "ok", reason2
    assert np.isfinite(payload2["test_score"])


# ---------------------------------------------------------------------------
# Two-phase worker protocol — an explicit preparation stage outside the
# training deadline, and parent/worker model ownership
# ---------------------------------------------------------------------------

try:
    import torch
except ImportError:  # minimal environments without the framework stack
    torch = None

torch_required = pytest.mark.skipif(torch is None,
                                    reason="torch is not installed")

from tabmini.analysis._fold_doubles import (  # noqa: E402
    CachingPrepEstimator,
    CrashInFitEstimator,
)


def test_preparation_runs_outside_the_training_deadline(data, tmp_path,
                                                        monkeypatch):
    """A fresh worker's model load (its preparation stage) must not be
    charged against the fold's training deadline. The load (10 s) exceeds
    the 5 s per-fold limit, so under the old protocol — where everything the
    worker does counts against one deadline — the fold times out; with the
    two-phase protocol the preparation gets its own budget (3x the limit)
    and the (fast) training gets the full limit."""
    X, y = data
    workdir = tmp_path / "w"
    workdir.mkdir()
    counter = tmp_path / "loads.txt"
    monkeypatch.setattr(scorer, "_launch_job_process", _launch_real_worker_in_group)
    t0 = time.monotonic()
    payload, status, reason = scorer._run_fold_windows(
        CachingPrepEstimator(prep_seconds=10.0, load_counter=str(counter)),
        X[:40], y[:40], X[40:], y[40:], "roc_auc", 5, False,
        workdir, workdir / "r.pkl", workdir / "ready.pkl", "fold")
    elapsed = time.monotonic() - t0
    assert status == "ok", f"{status}: {reason}"
    assert np.isfinite(payload["test_score"])
    # The fresh worker performed the load itself — in its preparation phase,
    # before it reported ready — and nothing else did.
    lines = counter.read_text().splitlines()
    assert len(lines) == 1
    assert int(lines[0]) != os.getpid(), "the fresh worker must load its own model"
    assert elapsed < 30, "the call must stay bounded (prep + fast fit)"


def test_posix_fork_worker_inherits_prepared_model(data, tmp_path):
    """POSIX: the parent's preparation stage loads the model once; the fork
    worker inherits it (COW) and must not load it again — the parent owns
    the master copy."""
    X, y = data
    counter = tmp_path / "loads.txt"
    est = CachingPrepEstimator(prep_seconds=0.5, load_counter=str(counter))
    try:
        CachingPrepEstimator._loaded_in_this_process = False
        assert scorer._prepare_model(est, "baseline", "caching", None)
        # The parent loaded it (one counter line, the parent's pid).
        lines = counter.read_text().splitlines()
        assert lines == [str(os.getpid())]

        workdir = tmp_path / "w"
        workdir.mkdir()
        payload, status, reason = scorer._run_fold_posix(
            est, X[:40], y[:40], X[40:], y[40:], "roc_auc", 30, False,
            workdir / "r.pkl", workdir / "ready.pkl", "fold")
        assert status == "ok", f"{status}: {reason}"
        assert np.isfinite(payload["test_score"])
        # The worker's preparation was a cache hit: no second load.
        lines = counter.read_text().splitlines()
        assert lines == [str(os.getpid())], "the fork worker must not reload"
    finally:
        CachingPrepEstimator._loaded_in_this_process = False


def test_nonposix_parent_holds_no_model(tmp_path):
    """A non-POSIX parent runs the file-only preparation stage: it must not
    keep a (unnecessary, unpicklable) copy of the model."""
    counter = tmp_path / "loads.txt"
    est = CachingPrepEstimator(prep_seconds=0.5, load_counter=str(counter))
    try:
        CachingPrepEstimator._loaded_in_this_process = False
        est.prepare(load_model=False, place_on_device=False)
        assert CachingPrepEstimator._loaded_in_this_process is False
        assert not counter.exists() or not counter.read_text().strip()
    finally:
        CachingPrepEstimator._loaded_in_this_process = False


def _build_shrunken_hf_checkpoint(tmp_path, monkeypatch, shrunk=None):
    """Build a small HyperFast checkpoint with the official architecture's
    shared-duplicate structure and point the wrapper module's pinned hash
    constant at it (monkeypatched).

    The model is constructed under a 1-thread torch cap so the fixture
    itself never grows the parent process's OpenMP pool (fork-safety — see
    test_parent_prewarm_does_not_deadlock_other_framework_forks).

    Returns (checkpoint_dir, checkpoint_path, wrapper_module).
    """
    torch = pytest.importorskip("torch")
    import hashlib
    from types import SimpleNamespace

    hfconfig = pytest.importorskip("hyperfast.config")
    from hyperfast.model import HyperFast as HFModel
    from tabmini.estimators import HyperFast as hf_mod

    if shrunk is None:
        shrunk = {"n_dims": 32, "max_categories": 8, "hn_hidden_size": 32,
                  "hn_n_layers": 3, "main_n_layers": 3, "rf_size": 2048}
    monkeypatch.setattr(hfconfig, "config",
                        {**dict(hfconfig.config), **shrunk})

    def module_paths(module, prefix=""):
        yield prefix, module
        for name, child in module.named_children():
            yield from module_paths(child, f"{prefix}{name}.")

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        m = HFModel(SimpleNamespace(**hfconfig.config, device="cpu",
                                    torch_pca=False, nn_bias=False))
        sd = {f"{prefix}{pname}": param.data.clone()
              for prefix, mod in module_paths(m)
              for pname, param in mod._parameters.items()
              if param is not None}
    finally:
        torch.set_num_threads(prev_threads)
    assert len(sd) > len(list(m.named_parameters())), \
        "expected shared duplicates in this architecture"

    ckpt_dir = tmp_path / "hf"
    ckpt_dir.mkdir()
    ckpt = ckpt_dir / "hyperfast.ckpt"
    torch.save(sd, ckpt, _use_new_zipfile_serialization=True)
    monkeypatch.setattr(hf_mod, "_HYPERFAST_CHECKPOINT_SHA256",
                        hashlib.sha256(ckpt.read_bytes()).hexdigest())
    return ckpt_dir, ckpt, hf_mod


@torch_required
def test_real_hyperfast_in_fork_worker_reuses_prewarm(data, tmp_path,
                                                      monkeypatch):
    """Small real-HyperFast integration check: the real wrapper and the real
    shared-aware checkpoint loaders, in a real fork worker. The parent's
    preparation stage performs the (counted) shared-aware load; the worker
    inherits the prewarmed model and must not load the checkpoint a second
    time. fit() completing at all proves the library's cache hit — the
    native strict load would raise on this checkpoint's duplicate keys."""
    torch = pytest.importorskip("torch")
    from hyperfast import HyperFastClassifier
    from tabmini.estimators.HyperFast import HyperFast as HFWrapper

    X, y = data
    ckpt_dir, ckpt, hf_mod = _build_shrunken_hf_checkpoint(tmp_path,
                                                           monkeypatch)
    loads = tmp_path / "loads.txt"
    real_loader = hf_mod.load_torch_checkpoint

    def counting_loader(path):
        with open(loads, "a") as f:
            f.write(f"{os.getpid()}\n")
        return real_loader(path)

    monkeypatch.setattr(hf_mod, "load_torch_checkpoint", counting_loader)
    monkeypatch.setattr(HyperFastClassifier, "_model_cache", {})

    est = HFWrapper(path=ckpt_dir, n_ensemble_configurations=2,
                    kwargs={"torch_pca": False})
    assert scorer._prepare_model(est, "baseline", "hyperfast", None)
    assert [os.getpid()] == [int(l) for l in loads.read_text().splitlines()], \
        "the parent's preparation must load the model exactly once"

    workdir = tmp_path / "w"
    workdir.mkdir()
    payload, status, reason = scorer._run_fold_posix(
        est, X[:40], y[:40], X[40:], y[40:], "roc_auc", 120, False,
        workdir / "r.pkl", workdir / "ready.pkl", "fold")
    assert status == "ok", f"{status}: {reason}"
    assert np.isfinite(payload["test_score"])
    # The fork worker inherited the prewarmed model (COW): no second load.
    assert [os.getpid()] == [int(l) for l in loads.read_text().splitlines()], \
        "the fork worker must inherit the prewarmed model, not reload"


@torch_required
def test_parent_prewarm_does_not_deadlock_other_framework_forks(data, tmp_path,
                                                                monkeypatch):
    """The parent's preparation stage must not leave the parent's OpenMP
    (libgomp) worker pool grown. In the pinned stack torch and xgboost share
    the same libgomp instance, and a fold worker forked *after* the pool was
    grown inherits a pool whose worker threads no longer exist — its first
    OpenMP parallel region (an xgboost fit) then deadlocks until the
    per-fold deadline. The prewarm therefore runs its torch setup under a
    1-thread cap (restored afterwards): the parent's pool stays at one
    (the main) thread, and each forked child grows its own pool on demand.

    n_dims=128 is the smallest shrunken config verified to make the prewarm's
    checkpoint copies spawn libgomp worker threads when the cap is missing
    (the checkpoint copies, not the model construction, cross libgomp's
    parallelism threshold); with smaller configs the unfixed code would not
    grow the pool and could not reproduce the hazard. It keeps the test
    checkpoint at ~134 MB instead of multi-GB.
    """
    torch = pytest.importorskip("torch")
    xgb = pytest.importorskip("xgboost")
    import multiprocessing
    from hyperfast import HyperFastClassifier
    from tabmini.estimators.HyperFast import HyperFast as HFWrapper

    ckpt_dir, ckpt, hf_mod = _build_shrunken_hf_checkpoint(
        tmp_path, monkeypatch,
        shrunk={"n_dims": 128, "max_categories": 8, "hn_hidden_size": 1024,
                "hn_n_layers": 3, "main_n_layers": 3, "rf_size": 2048})
    monkeypatch.setattr(HyperFastClassifier, "_model_cache", {})

    est = HFWrapper(path=ckpt_dir, n_ensemble_configurations=2,
                    kwargs={"torch_pca": False})
    assert scorer._prepare_model(est, "baseline", "hyperfast", None)

    # A forked child fitting xgboost (a different framework's fold) must
    # complete promptly. On the unfixed prewarm this hangs: the shared
    # libgomp pool was grown in the parent, and the child's first parallel
    # region waits on threads that died with the fork.
    X, y = data
    ctx = multiprocessing.get_context("fork")
    q = ctx.Queue()

    def child():
        xgb.XGBClassifier(n_estimators=2, max_depth=2,
                          random_state=0).fit(X[:40], y[:40])
        q.put("ok")

    p = ctx.Process(target=child)
    p.start()
    p.join(30)
    hung = p.is_alive()
    if hung:
        p.terminate()
    p.join()
    assert not hung, ("a forked xgboost fit deadlocked after the parent's "
                      "preparation stage (OpenMP pool grown in the parent — "
                      "fork-after-OpenMP-init)")
    assert q.get(timeout=5) == "ok"


def test_crash_after_ready_is_failed_not_hang(data, tmp_path, monkeypatch):
    """A worker that dies during training (after reporting ready) is a
    failed fold — the parent must report it and move on, never hang."""
    X, y = data
    workdir = tmp_path / "w"
    workdir.mkdir()
    monkeypatch.setattr(scorer, "_launch_job_process", _launch_real_worker_in_group)
    t0 = time.monotonic()
    payload, status, reason = scorer._run_fold_windows(
        CrashInFitEstimator(), X[:40], y[:40], X[40:], y[40:], "roc_auc", 30,
        False, workdir, workdir / "r.pkl", workdir / "ready.pkl", "fold")
    elapsed = time.monotonic() - t0
    assert status == "failed", f"{status}: {reason}"
    assert "exited without reporting" in reason
    assert elapsed < 15, "a crashed worker must be detected promptly"


_FOLD_RUNNER_MARKER = "tabmini.analysis._fold_runner"


def _find_fold_runner_pids() -> list:
    """PIDs whose command line contains the fold-runner marker — i.e. what
    ``pgrep -f tabmini.analysis._fold_runner`` would report. Falls back to
    scanning /proc when the pgrep binary is not installed (minimal
    containers), so the "no worker survives" check works everywhere."""
    try:
        check = subprocess.run(["pgrep", "-f", _FOLD_RUNNER_MARKER],
                               capture_output=True, text=True)
    except FileNotFoundError:  # no pgrep binary in this environment
        pids = []
        for entry in os.listdir("/proc"):
            if not entry.isdigit() or int(entry) == os.getpid():
                continue
            try:
                with open(f"/proc/{entry}/cmdline", "rb") as fh:
                    cmdline = fh.read().decode("utf-8", "replace")
            except OSError:  # process gone or unreadable
                continue
            if _FOLD_RUNNER_MARKER in cmdline:
                pids.append(int(entry))
        return pids
    if check.returncode != 0:
        return []
    return [int(line) for line in check.stdout.split() if line.strip().isdigit()]


def test_hung_preparation_is_timeout_with_cleanup(data, tmp_path, monkeypatch):
    """A preparation phase that never finishes is bounded by its own budget:
    the tree is killed, a timeout (naming preparation) is recorded, and no
    worker process survives."""
    X, y = data
    workdir = tmp_path / "w"
    workdir.mkdir()
    monkeypatch.setattr(scorer, "_launch_job_process", _launch_real_worker_in_group)
    t0 = time.monotonic()
    payload, status, reason = scorer._run_fold_windows(
        CachingPrepEstimator(prep_seconds=60.0), X[:40], y[:40], X[40:], y[40:],
        "roc_auc", 2, False, workdir, workdir / "r.pkl", workdir / "ready.pkl",
        "fold")
    elapsed = time.monotonic() - t0
    assert status == "timeout", f"{status}: {reason}"
    assert "preparation" in reason
    assert elapsed < 20, f"the hung preparation must be bounded (took {elapsed:.1f}s)"
    # No worker process may survive the kill.
    t_end = time.monotonic() + 5
    while time.monotonic() < t_end:
        if not _find_fold_runner_pids():  # no matching process
            break
        time.sleep(0.5)
    assert not _find_fold_runner_pids(), "a killed preparation worker survived"


# ---------------------------------------------------------------------------
# Estimator base path (checkpoint cache location) is explicit
# ---------------------------------------------------------------------------

def test_compare_default_base_path_is_working_directory(data, tmp_path, monkeypatch):
    """Back-compat: without ``estimator_base_path`` the estimators' base path
    is the working directory (where the historical ``path=...`` layout is)."""
    X, y = data
    captured = []

    def fake_get_estimators(base_path, *a, **k):
        captured.append(Path(base_path))
        return {}

    monkeypatch.setattr(scorer, "get_estimators_with", fake_get_estimators)
    scorer.compare(
        "subject", Boom(), {"ds": (X, y)}, tmp_path,
        scoring_method="roc_auc", cv=2, time_limit=60,
        methods=set(), device="cpu", kwargs_per_classifier={},
    )
    assert captured == [tmp_path]


def test_compare_explicit_estimator_base_path(data, tmp_path, monkeypatch):
    """An explicit ``estimator_base_path`` (the shared checkpoint cache dir)
    is used for the baseline estimators, separate from the working dir."""
    X, y = data
    captured = []

    def fake_get_estimators(base_path, *a, **k):
        captured.append(Path(base_path))
        return {}

    monkeypatch.setattr(scorer, "get_estimators_with", fake_get_estimators)
    scorer.compare(
        "subject", Boom(), {"ds": (X, y)}, tmp_path,
        scoring_method="roc_auc", cv=2, time_limit=60,
        methods=set(), device="cpu", kwargs_per_classifier={},
        estimator_base_path=tmp_path / "cache",
    )
    assert captured == [tmp_path / "cache"]


def test_top_level_compare_forwards_estimator_base_path(data, tmp_path,
                                                         monkeypatch):
    """The public ``tabmini.compare`` (what example.py and the container runs
    call) must forward ``estimator_base_path`` to the scorer — the container
    E2E failed with a TypeError when only the scorer had gained the kwarg."""
    import tabmini
    X, y = data
    captured = {}

    def fake_scorer_compare(*args, **kwargs):
        captured["base"] = kwargs.get("estimator_base_path")
        return {"ds": {"xgboost": (0.5, 0.5), "subject": (0.6, 0.6)}}

    monkeypatch.setattr(scorer, "compare", fake_scorer_compare)
    tabmini.compare(
        "subject", Boom(), {"ds": (X, y)}, tmp_path,
        scoring_method="roc_auc", cv=2, time_limit=60,
        methods={"xgboost"}, device="cpu", n_jobs=1,
        estimator_base_path=tmp_path / "cache",
    )
    assert Path(captured["base"]) == tmp_path / "cache"

# ---------------------------------------------------------------------------
# Zombie-aware process-group waits
# ---------------------------------------------------------------------------
class _FakeClock:
    """Simulated monotonic clock: sleep advances the time instead of
    blocking, so wait loops can be asserted on deterministically."""

    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, dt):
        self.now += dt


class _FakeProc:
    """The direct child as ``_kill_fork_tree`` sees it: a pid and join()."""

    def __init__(self, pid=4242):
        self.pid = pid

    def is_alive(self):
        return False

    def join(self, timeout=None):
        pass


def _record_killpg(monkeypatch):
    calls = []
    monkeypatch.setattr(os, "killpg", lambda pgid, sig: calls.append(sig))
    return calls


def test_kill_tree_all_zombie_group_no_escalation_and_no_wait(monkeypatch):
    """A group whose only members are unreaped zombies holds no work: the
    cleanup must end without consuming the grace / post-kill windows and
    without a SIGKILL escalation (signals cannot reach a zombie). The
    group still counts as *occupied* for the recycled-id safety check,
    so the initial SIGTERM is still sent."""
    clock = _FakeClock()
    monkeypatch.setattr(scorer, "time", clock)
    monkeypatch.setattr(scorer, "_group_members", lambda pgid: {99999: "Z"})
    calls = _record_killpg(monkeypatch)
    scorer._kill_fork_tree(_FakeProc())
    assert calls == [signal.SIGTERM]
    assert clock.now < 1.0, f"waited {clock.now}s on a zombie-only group"


def test_kill_tree_live_member_still_escalates(monkeypatch):
    """A genuinely running descendant past the grace window must still
    receive the SIGKILL escalation — the zombie shortcut must not weaken
    real cleanup."""
    clock = _FakeClock()
    monkeypatch.setattr(scorer, "time", clock)
    monkeypatch.setattr(scorer, "_group_members", lambda pgid: {99999: "S"})
    calls = _record_killpg(monkeypatch)
    scorer._kill_fork_tree(_FakeProc())
    assert calls == [signal.SIGTERM, signal.SIGKILL]
    assert clock.now >= 2 * 5.0, "grace + post-kill windows must be waited"


def test_kill_tree_empty_group_never_signals(monkeypatch):
    """A group with no members (possibly already recycled) must never be
    signaled; the direct child is merely reaped."""
    clock = _FakeClock()
    monkeypatch.setattr(scorer, "time", clock)
    monkeypatch.setattr(scorer, "_group_members", lambda pgid: {})
    calls = _record_killpg(monkeypatch)
    scorer._kill_fork_tree(_FakeProc())
    assert calls == []
    assert clock.now < 1.0


def test_kill_tree_without_proc_keeps_legacy_escalation(monkeypatch):
    """Non-Linux POSIX (no /proc): the legacy worker-liveness-based
    escalation is unchanged."""
    clock = _FakeClock()
    monkeypatch.setattr(scorer, "time", clock)
    monkeypatch.setattr(scorer, "_group_members", lambda pgid: None)
    calls = _record_killpg(monkeypatch)

    class _StubbornProc(_FakeProc):
        def is_alive(self):
            return True  # survives SIGTERM; only SIGKILL ends it

    scorer._kill_fork_tree(_StubbornProc())
    assert calls == [signal.SIGTERM, signal.SIGKILL]


class _RawForkProc:
    """An ``os.fork()`` child seen as the multiprocessing-style ``proc``
    that ``_kill_fork_tree`` expects (pid + join)."""

    def __init__(self, pid):
        self.pid = pid
        self._reaped = False

    def _try_reap(self):
        if not self._reaped:
            p, _ = os.waitpid(self.pid, os.WNOHANG)
            self._reaped = (p == self.pid)
        return self._reaped

    def is_alive(self):
        return not self._try_reap()

    def join(self, timeout=None):
        end = time.monotonic() + timeout if timeout is not None else None
        while True:
            if self._try_reap():
                return
            if end is not None and time.monotonic() >= end:
                return
            time.sleep(0.01)


def test_kill_tree_returns_promptly_when_only_zombies_remain(tmp_path):
    """Native /proc check of the zombie fast path, with real processes:
    the whole tree is dead and only unreaped zombies remain in the group
    (worker + one descendant). The cleanup must return promptly; the old
    code counted the zombies as live work and waited out the full grace
    + 10 s windows (~15 s).

    The construction is deterministic on any host: the worker C is a
    zombie this process controls (it is not reaped before the call), and
    the descendant G is held as a zombie by a dedicated non-reaping
    holder P that moved itself out of the group — so G's zombie cannot
    be collected by init while P lives.
    """
    if not Path("/proc").is_dir():
        pytest.skip("requires Linux /proc")
    marker = tmp_path / "descendant-pid"
    c_pid = os.fork()
    if c_pid == 0:
        # C: the "worker" — its own session and process group.
        os.setsid()
        p_pid = os.fork()
        if p_pid == 0:
            # P: the non-reaping holder. It forks G first (so G lands in
            # C's group), then moves itself out of the group.
            g_pid = os.fork()
            if g_pid == 0:
                time.sleep(0.3)
                os._exit(0)
            os.setpgid(0, 0)
            marker.write_text(str(g_pid))
            time.sleep(15)
            os._exit(0)
        os._exit(0)  # C "crashes" immediately, leaving G behind
    # Parent (the test process) continues here.
    t_end = time.monotonic() + 10
    while not marker.exists() and time.monotonic() < t_end:
        time.sleep(0.02)
    assert marker.exists(), "holder process did not start"
    g_pid = int(marker.read_text())
    t_end = time.monotonic() + 10
    while _pid_alive(g_pid) and time.monotonic() < t_end:
        time.sleep(0.02)
    assert not _pid_alive(g_pid), "descendant did not die"
    t0 = time.monotonic()
    scorer._kill_fork_tree(_RawForkProc(c_pid))
    elapsed = time.monotonic() - t0
    assert elapsed < 2.0, (
        f"cleanup spent {elapsed:.1f}s on a group whose only members are "
        "unreaped zombies"
    )




def test_windows_crashed_worker_kills_descendants_via_job_close(data, tmp_path,
                                                                monkeypatch):
    """A worker crash must not leave its training descendants running.
    The old cleanup only terminated the tree while the direct worker
    was still alive; the job object outlives the worker — closing
    it kills the whole tree regardless of the worker's exit state.

    Real processes on Linux: the fake launcher wraps a real subprocess in
    its own process group (the POSIX analogue of a KILL_ON_JOB_CLOSE job);
    the "worker" spawns a long-running descendant, writes its pid, and
    crashes without reporting. The fold must report ``failed``, the
    descendant must be gone *before the call returns* (i.e. before the
    next fold starts), and the next fold must run normally.
    """
    X, y = data
    workdir = tmp_path / "foldwork"
    workdir.mkdir()
    marker = tmp_path / "descendant.pid"
    worker = tmp_path / "worker.py"
    worker.write_text(
        "import subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', "
        "'import time; time.sleep(300)'])\n"
        f"with open({str(marker)!r}, 'w') as f:\n"
        "    f.write(str(child.pid))\n"
        "time.sleep(0.5)  # the descendant is up before we crash\n"
        "sys.exit(3)      # crash without reporting\n"
    )
    real_popen = subprocess.Popen
    launched = {"n": 0}

    def fake_launch(cmd):
        assert cmd[1:3] == ["-m", "tabmini.analysis._fold_runner"]
        launched["n"] += 1
        argv = ([sys.executable, str(worker)] if launched["n"] == 1 else cmd)
        return _PosixJobProcess(real_popen(argv, preexec_fn=os.setsid))
    monkeypatch.setattr(scorer, "_launch_job_process", fake_launch)

    # Fold 1: the worker crashes while its descendant is running.
    payload, status, reason = scorer._run_fold_windows(
        fast_lr(), X[:40], y[:40], X[40:], y[40:], "roc_auc", 60, False,
        workdir, workdir / "result1.pkl", workdir / "ready1.pkl", "fold1")
    assert status == "failed", reason
    assert marker.exists(), "the worker never started its descendant"
    # SIGKILL delivery is not instantaneous: give it a bounded grace
    # before concluding. A real survivor (sleep 300) would outlive it.
    descendant = int(marker.read_text())
    t_end = time.monotonic() + 5
    while _pid_alive(descendant) and time.monotonic() < t_end:
        time.sleep(0.02)
    assert not _pid_alive(descendant), (
        "a descendant of the crashed worker survived the fold"
    )

    # The benchmark continues: the next fold (real worker) completes ok.
    payload2, status2, reason2 = scorer._run_fold_windows(
        fast_lr(), X[:40], y[:40], X[40:], y[40:], "roc_auc", 60, False,
        workdir, workdir / "result2.pkl", workdir / "ready2.pkl", "fold2")
    assert status2 == "ok", reason2
    assert np.isfinite(payload2["test_score"])


# ---------------------------------------------------------------------------
# Custom estimator definitions in fresh workers
# ---------------------------------------------------------------------------
_MAIN_DRIVER_SOURCE = '''
"""Standalone driver for the fresh-worker payload handoff.

This script's top level is the __main__ in question: the custom classes
below are defined here, so no other module can import them. The
driver plays the parent's role (writes the payload with the production
writer) and launches the real worker entry point in a fresh interpreter;
each scenario's score must match an in-process reference.
"""
import os
import pickle
import subprocess
import sys

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.pipeline import Pipeline

sys.path.insert(0, @@REPO_ROOT@@)
from tabmini.analysis import scorer


class MainTransformer(BaseEstimator, TransformerMixin):
    """Custom transformer defined in this script's __main__."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return 2.0 * X


class MainEstimator(ClassifierMixin, BaseEstimator):
    """Lightweight custom estimator defined in this script's __main__."""

    def fit(self, X, y):
        y = np.asarray(y)
        self.p1_ = float(y.mean())
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        return np.full(len(X), 1 if self.p1_ > 0.5 else 0, dtype=int)

    def predict_proba(self, X):
        return np.column_stack([1.0 - self.p1_, np.full(len(X), self.p1_)])


X = np.random.RandomState(0).rand(60, 4)
y = (X[:, 0] + 0.2 * X[:, 1] > 0.5).astype(int)
X_tr, y_tr, X_te, y_te = X[:40], y[:40], X[40:], y[40:]
workdir = sys.argv[1]


def run_worker(tag, estimator, expected):
    payload_path = os.path.join(workdir, f"payload_{tag}.pkl")
    result_path = os.path.join(workdir, f"result_{tag}.pkl")
    ready_path = os.path.join(workdir, f"ready_{tag}.pkl")
    scorer._write_payload(payload_path, {
        "estimator": estimator,
        "X_tr": X_tr, "y_tr": y_tr, "X_te": X_te, "y_te": y_te,
        "scoring": "accuracy",
        "collect_best_params": False,
    })
    env = dict(os.environ)
    env["PYTHONPATH"] = @@REPO_ROOT@@ + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-m", "tabmini.analysis._fold_runner",
         payload_path, result_path, ready_path],
        capture_output=True, text=True, timeout=120, env=env,
    )
    assert proc.returncode == 0, (
        f"{tag}: worker exit {proc.returncode}: {proc.stderr}")
    with open(result_path, "rb") as f:
        res = pickle.load(f)
    assert "error" not in res, f"{tag}: {res.get('error')}"
    assert abs(res["test_score"] - expected) < 1e-12, (
        f"{tag}: score {res['test_score']} != expected {expected}")
    print(f"{tag}: OK ({res['test_score']:.6f})")


# Scenario 1: custom estimator + custom transformer, both __main__-defined,
# in a Pipeline; the reference is an in-process twin of the pipeline.
ref1 = Pipeline([("scale", MainTransformer()), ("est", MainEstimator())])
ref1.fit(X_tr, y_tr)
run_worker(
    "main_pipeline",
    Pipeline([("scale", MainTransformer()), ("est", MainEstimator())]),
    float(np.mean(ref1.predict(X_te) == y_te)))

# Scenario 2: an estimator imported from an ordinary module keeps working
# through the same handoff.
from sklearn.linear_model import LogisticRegression
ref2 = LogisticRegression(max_iter=200, random_state=0).fit(X_tr, y_tr)
run_worker(
    "module_estimator",
    LogisticRegression(max_iter=200, random_state=0),
    float(ref2.score(X_te, y_te)))
'''


def test_main_defined_estimator_reaches_fitting_in_fresh_worker(tmp_path):
    """An estimator — and a transformer inside a Pipeline — defined in the
    calling script's __main__ must be transferred to the fresh fold worker,
    reach fitting, and return its score (cloudpickle is the transfer mechanism;
    plain pickle cannot reconstruct __main__ classes). Estimators imported
    from ordinary modules must keep working through the same handoff.

    The driver is a standalone process: its top level is exactly the
    __main__ context in question, and it launches the real worker entry
    point as a subprocess (no ML frameworks loaded in this test).
    """
    driver = tmp_path / "driver.py"
    driver.write_text(_MAIN_DRIVER_SOURCE.replace(
        "@@REPO_ROOT@@", repr(str(REPO_ROOT))))
    workdir = tmp_path / "driverwork"
    workdir.mkdir()
    proc = subprocess.run(
        [sys.executable, str(driver), str(workdir)],
        capture_output=True, text=True, timeout=300,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "main_pipeline: OK" in proc.stdout, proc.stdout
    assert "module_estimator: OK" in proc.stdout, proc.stdout


def test_windows_unserializable_estimator_fails_with_diagnostic(data, tmp_path,
                                                                monkeypatch):
    """An estimator that cannot be serialized (here: it holds a live lock)
    must fail the fold with a clear reason that names the mechanism and the
    estimator type, and no worker may be launched."""
    X, y = data
    workdir = tmp_path / "w"
    workdir.mkdir()

    class LockHolder(ClassifierMixin, BaseEstimator):
        def __init__(self):
            self._lock = threading.Lock()

        def fit(self, X, y):
            return self

        def predict_proba(self, X):
            return np.tile([0.5, 0.5], (len(X), 1))

    def fake_launch(cmd):
        raise AssertionError("no worker may be launched for an "
                             "unserializable payload")
    monkeypatch.setattr(scorer, "_launch_job_process", fake_launch)
    payload, status, reason = scorer._run_fold_windows(
        LockHolder(), X[:40], y[:40], X[40:], y[40:], "roc_auc", 30,
        False, workdir, workdir / "r.pkl", workdir / "ready.pkl", "fold")
    assert status == "failed", reason
    assert "could not serialize the fold payload" in reason
    assert "LockHolder" in reason


# ---------------------------------------------------------------------------
# Windows job-object ABI layout and handle ownership
# ---------------------------------------------------------------------------
# WAIT_TIMEOUT (winbase.h): what WaitForSingleObject returns when the wait
# object is open but not signaled (a 0 ms timeout expires). A stale
# CloseHandle on the value instead gives WAIT_FAILED (0xFFFFFFFF).
_WAIT_TIMEOUT = 0x102


def _fresh_k32_state(fail_at=None, exit_code=0):
    """Shared state for the fake kernel32 below: call records plus the
    handle values it allocates (each unique, like a real kernel)."""
    state = {
        "calls": [], "closed": [], "waited": [], "terminated": [],
        "resumed": [], "set_info_sizes": [],
        "fail_at": fail_at, "exit_code": exit_code,
        "job": None, "proc": None, "thread": None, "_n": 0,
    }
    return state


def _fake_k32(state):
    """A stand-in for ``ctypes.windll.kernel32`` backed by ``state``.

    Models the Windows semantics under test: every created handle gets a
    unique value, waiting on a process handle reports it already exited,
    and a closed handle value may be re-issued by the kernel for an
    unrelated object — so closing or waiting on a released value again is
    an observable hazard, which the tests assert against.
    """

    def alloc():
        state["_n"] += 0x10
        return state["_n"]

    def create_job_object(a, b):
        state["calls"].append("CreateJobObjectW")
        if state["fail_at"] == "CreateJobObjectW":
            return None
        state["job"] = alloc()
        return state["job"]

    def set_information_job_object(job, info_class, info_ref, size):
        state["calls"].append("SetInformationJobObject")
        if state["fail_at"] == "SetInformationJobObject":
            return False
        state["set_info_sizes"].append(size)
        return True

    def create_process_w(*args):
        state["calls"].append("CreateProcessW")
        if state["fail_at"] == "CreateProcessW":
            return False
        pi = ctypes.cast(args[9],
                         ctypes.POINTER(scorer._PROCESS_INFORMATION)).contents
        state["proc"] = alloc()
        state["thread"] = alloc()
        pi.hProcess = state["proc"]
        pi.hThread = state["thread"]
        pi.dwProcessId = 4242
        pi.dwThreadId = 4243
        return True

    def assign_process_to_job_object(job, process):
        state["calls"].append("AssignProcessToJobObject")
        return state["fail_at"] != "AssignProcessToJobObject"

    def terminate_process(process, code):
        state["calls"].append("TerminateProcess")
        state["terminated"].append(process)
        return True

    def resume_thread(thread):
        state["calls"].append("ResumeThread")
        state["resumed"].append(thread)
        return 0

    def close_handle(h):
        state["calls"].append("CloseHandle")
        state["closed"].append(h)
        return True

    def wait_for_single_object(h, ms):
        state["calls"].append("WaitForSingleObject")
        state["waited"].append(h)
        return 0  # WAIT_OBJECT_0: the object is signaled (already exited)

    def get_exit_code_process(h, code_ref):
        state["calls"].append("GetExitCodeProcess")
        # code_ref is a ctypes.byref(c_ulong); write through the pointer.
        ctypes.cast(code_ref, ctypes.POINTER(ctypes.c_ulong)).contents.value = (
            state["exit_code"])
        return True

    # Plain functions (attribute-settable): the launcher assigns
    # ``CreateJobObjectW.restype`` before calling it.
    return types.SimpleNamespace(
        CreateJobObjectW=create_job_object,
        SetInformationJobObject=set_information_job_object,
        CreateProcessW=create_process_w,
        AssignProcessToJobObject=assign_process_to_job_object,
        TerminateProcess=terminate_process,
        ResumeThread=resume_thread,
        CloseHandle=close_handle,
        WaitForSingleObject=wait_for_single_object,
        GetExitCodeProcess=get_exit_code_process,
    )


def _launch_with_fake_k32(monkeypatch, fail_at=None, exit_code=0):
    state = _fresh_k32_state(fail_at=fail_at, exit_code=exit_code)
    k32 = _fake_k32(state)
    # WinDLL and get_last_error do not exist off-Windows: create both for
    # the launcher (the failure paths read the last error).
    monkeypatch.setattr(ctypes, "WinDLL", lambda *a, **kw: k32, raising=False)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 24, raising=False)
    monkeypatch.setattr(scorer, "os", types.SimpleNamespace(name="nt"))
    return k32, state


def test_job_object_struct_layout_matches_windows_abi():
    """The ctypes layout must match the Windows ABI exactly — a wrong
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION size makes SetInformationJobObject
    fail with ERROR_BAD_LENGTH (24), which prevents every Windows fold
    from starting. The IO_COUNTERS member has *six* 64-bit fields, not
    four.

    x64: 64 (JOBOBJECT_BASIC_LIMIT_INFORMATION) + 48 (IO_COUNTERS) + 4 x 8
    (the memory-limit fields) = 144, with ProcessMemoryLimit at offset 112.
    The other two structures are pinned too (104 and 24 on x64).
    """
    if ctypes.sizeof(ctypes.c_void_p) != 8:
        pytest.skip("x64 is the product target")
    info = scorer._JOBOBJECT_EXTENDED_LIMIT_INFORMATION
    assert ctypes.sizeof(info) == 144
    # Where ProcessMemoryLimit actually sits in the layout: write a sentinel
    # through the field and locate its bytes in the raw buffer.
    sentinel = 0x1122334455667788
    data = (ctypes.c_ubyte * ctypes.sizeof(info))()
    inst = info.from_buffer(data)
    inst.ProcessMemoryLimit = sentinel
    assert bytes(data).find(struct.pack("<Q", sentinel)) == 112
    assert ctypes.sizeof(scorer._STARTUPINFOW) == 104
    assert ctypes.sizeof(scorer._PROCESS_INFORMATION) == 24


def test_launch_job_success_releases_only_thread_handle(monkeypatch):
    """The successful launch path. The job and the worker process
    handles are owned by the JobProcess; only the primary thread handle is
    consumed (resumed, then closed) at launch time. The size passed to
    SetInformationJobObject must be exactly the allocated structure's size
    — never a larger buffer than the allocated structure."""
    _k32, state = _launch_with_fake_k32(monkeypatch)
    proc = scorer._launch_job_process(["python", "-c", "pass"])
    assert proc.pid == 4242
    assert state["resumed"] == [state["thread"]]
    assert state["closed"] == [state["thread"]]
    assert state["set_info_sizes"] == [
        ctypes.sizeof(scorer._JOBOBJECT_EXTENDED_LIMIT_INFORMATION)]
    assert proc._job == state["job"]
    assert proc._h_process == state["proc"]


def test_launch_job_partial_failures_release_only_acquired_handles(monkeypatch):
    """Each launcher failure path releases exactly the resources that
    were actually acquired — and only those."""
    # CreateJobObjectW failure: nothing was acquired, nothing released.
    _k32, state = _launch_with_fake_k32(monkeypatch,
                                        fail_at="CreateJobObjectW")
    with pytest.raises(OSError, match="CreateJobObjectW"):
        scorer._launch_job_process(["python"])
    assert state["closed"] == []

    # SetInformationJobObject failure: only the job handle is released.
    _k32, state = _launch_with_fake_k32(monkeypatch,
                                        fail_at="SetInformationJobObject")
    with pytest.raises(OSError, match="SetInformationJobObject"):
        scorer._launch_job_process(["python"])
    assert state["closed"] == [state["job"]]

    # CreateProcessW failure: the job is released; no process or thread
    # handle exists yet, so none may be closed or terminated.
    _k32, state = _launch_with_fake_k32(monkeypatch,
                                        fail_at="CreateProcessW")
    with pytest.raises(OSError, match="CreateProcessW"):
        scorer._launch_job_process(["python"])
    assert state["closed"] == [state["job"]]
    assert state["terminated"] == []

    # AssignProcessToJobObject failure: the still-suspended worker is
    # terminated first, then every acquired handle (process, thread, job)
    # is released exactly once.
    _k32, state = _launch_with_fake_k32(monkeypatch,
                                        fail_at="AssignProcessToJobObject")
    with pytest.raises(OSError, match="AssignProcessToJobObject"):
        scorer._launch_job_process(["python"])
    assert state["terminated"] == [state["proc"]]
    assert state["closed"] == [state["proc"], state["thread"], state["job"]]


def test_job_process_termination_releases_each_handle_exactly_once():
    """Repeated termination (the deadline path and the ``finally``
    block both call it) must close each owned handle at most once — a
    second CloseHandle on the same value could hit an object the kernel
    re-issued to someone else — and must invalidate both handles."""
    state = _fresh_k32_state()
    k32 = _fake_k32(state)
    job, proc_h = state["_n"] + 0x10, state["_n"] + 0x20
    jobproc = scorer.JobProcess(k32, job=job, h_process=proc_h, pid=4242)
    jobproc.terminate_tree(timeout=1)
    jobproc.terminate_tree(timeout=1)
    jobproc.terminate_tree(timeout=1)
    assert state["closed"].count(job) == 1
    assert state["closed"].count(proc_h) == 1
    # The job is closed first (that close is the kill), then the process
    # handle; nothing else.
    assert state["closed"] == [job, proc_h]
    # Exactly one wait cycle on the process handle (the bounded wait plus
    # the zero-timeout poll that reads the exit code), all before release;
    # the no-op guarantee for later calls is pinned by the next test.
    assert state["waited"] == [proc_h, proc_h]
    assert jobproc._job is None
    assert jobproc._h_process is None


def test_job_process_released_values_never_waited_queried_or_closed_again():
    """After release, no wait, query, or close may use a released value —
    the kernel may have re-issued it for an unrelated object. The exit code
    is captured before the handles are released, so poll()/wait() after
    release report it without touching the kernel."""
    state = _fresh_k32_state()
    k32 = _fake_k32(state)
    job, proc_h = state["_n"] + 0x10, state["_n"] + 0x20
    jobproc = scorer.JobProcess(k32, job=job, h_process=proc_h, pid=4242)
    jobproc.terminate_tree(timeout=1)
    assert jobproc.returncode == 0
    snapshot = (len(state["closed"]), len(state["waited"]),
                len(state["calls"]))
    jobproc.terminate_tree(timeout=1)
    jobproc.terminate_tree(timeout=1)
    assert jobproc.poll() == 0
    assert jobproc.wait(timeout=1) == 0
    assert (len(state["closed"]), len(state["waited"]),
            len(state["calls"])) == snapshot, (
        "a released handle value was waited on, queried, or closed again")


@pytest.mark.skipif(os.name != "nt", reason="native Windows job-object test")
def test_native_job_launcher_runs_trivial_worker_to_exit_zero():
    """The real CreateJobObjectW/CreateProcessW path — a trivial standard-library
    worker (no ML) runs to completion with exit code 0, and repeated termination
    afterwards is a safe no-op."""
    proc = scorer._launch_job_process(
        [sys.executable, "-c", "import sys; sys.exit(0)"])
    assert proc.wait(timeout=60) == 0
    proc.terminate_tree()
    proc.terminate_tree()  # everything already released: must be a no-op


@pytest.mark.skipif(os.name != "nt", reason="native Windows job-object test")
def test_native_repeated_termination_keeps_unrelated_event_handle_valid():
    """After the first termination has released the job and process handle
    values, an unrelated Event is created while those values are free —
    the kernel may hand one of them to the Event. The second termination
    must then be a no-op: if a released value were closed again, the Event
    would be gone (WAIT_FAILED). The test does not depend on Windows reusing
    a specific number; it proves only that a stale use is observable on this
    live object when the kernel cooperates (the deterministic double-use
    proof is the fake-kernel test above)."""
    proc = scorer._launch_job_process(
        [sys.executable, "-c", "import sys; sys.exit(0)"])
    proc.terminate_tree()  # releases the job + process handles
    k32 = ctypes.WinDLL("kernel32")
    k32.CreateEventW.restype = ctypes.c_void_p
    event = k32.CreateEventW(None, True, False, None)
    assert event
    proc.terminate_tree()  # second call: must not touch any handle again
    # WAIT_TIMEOUT: the Event is still open and unsignaled — if the second
    # termination had closed a released value the kernel re-issued to the
    # Event, this would be WAIT_FAILED (0xFFFFFFFF) instead.
    assert k32.WaitForSingleObject(event, 0) == _WAIT_TIMEOUT
    k32.CloseHandle(event)
