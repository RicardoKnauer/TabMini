import atexit
import contextlib
import ctypes
import inspect
import json
import multiprocessing
import os
import pickle
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import get_scorer
from sklearn.model_selection import check_cv

from tabmini.estimators import (
    get_estimators_with,
    is_sklearn_compatible,
    is_valid_time_limit,
    required_response_methods,
)

# Folds that are currently running: key -> {"kind": "fork"|"subprocess", "proc": ...,
# "pid": int}. The per-call ``finally`` blocks in ``_run_fold_posix`` /
# ``_run_fold_windows`` already handle every normal exit path; this registry plus
# the atexit hook below is the second safety net, so an exception,
# KeyboardInterrupt, or interpreter shutdown in the parent can never leave a
# fold's process tree (worker, the estimator's own multiprocessing children,
# subprocesses) running.
_ACTIVE_FOLDS: dict[str, dict] = {}


def _run_fold(estimator, X_tr, y_tr, X_te, y_te, scoring, collect_best_params):
    """Run one CV fold: clone, fit, score.

    Never raises; a failure is returned as ``{"error": ...}`` so callers can
    distinguish a *failed* fold (the worker reported) from a *killed* fold
    (no report at all).
    """
    try:
        # Pin the BLAS-family thread pools of this worker to a single thread
        # before fitting. The worker is forked from a parent whose BLAS runtime
        # may already be exercised, and forked children can start their pools
        # with a different thread count than a fresh process; a fixed
        # single-threaded reduction order keeps the fit itself (and any work
        # done directly in this worker) reproducible across process history.
        # Nested parallelism (e.g. a GridSearchCV subject whose inner
        # n_jobs=-1 spawns loky workers) is out of reach from here and can
        # still be sensitive to host load on numerical knife-edge folds.
        # Only BLAS pools are limited: the frameworks' own OpenMP training
        # threads are left untouched.
        try:
            from threadpoolctl import threadpool_limits
            threadpool_limits(limits=1, user_api="blas")
        except ImportError:
            pass
        estimator = clone(estimator)
        estimator.fit(X_tr, y_tr)
        scorer_obj = get_scorer(scoring)
        payload = {
            "test_score": float(scorer_obj(estimator, X_te, y_te)),
            "train_score": float(scorer_obj(estimator, X_tr, y_tr)),
            "best_params": None,
        }
        if collect_best_params and hasattr(estimator, "best_params_"):
            payload["best_params"] = dict(estimator.best_params_)
        return payload
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


# The preparation stage's own wall-clock budget, as a multiple of the
# per-fold (training) deadline: a slow model load must never be charged
# against the training deadline, yet a hung load must still be bounded.
# Three times the training limit covers realistic checkpoint loads (a
# multi-GB model taking longer to load than a small fold takes to fit)
# while keeping the worst case per fold bounded (3x + 1x).
_PREP_BUDGET_FACTOR = 3


def _invoke_prepare(prepare, load_model, place_on_device):
    """Call an estimator's ``prepare`` with the protocol kwargs it accepts.

    Estimators whose ``prepare`` predates the two-phase protocol (no
    ``load_model``/``place_on_device`` parameters) are called bare, so they
    keep working unchanged.
    """
    try:
        params = inspect.signature(prepare).parameters
    except (TypeError, ValueError):
        params = {}
    kwargs = {}
    if load_model is not None and "load_model" in params:
        kwargs["load_model"] = load_model
    if "place_on_device" in params:
        kwargs["place_on_device"] = place_on_device
    return prepare(**kwargs)


def _worker_prep_phase(estimator, result_path):
    """Worker-side preparation stage (phase 1 of the two-phase protocol).

    Runs the estimator's model preparation — checkpoint load into the
    process's model cache and device placement — in the worker, *outside*
    the training deadline the parent applies to phase 2. A fresh
    non-POSIX worker performs its own (explicit) load here; a POSIX fork
    worker typically hits the model cache the parent populated (COW).

    Returns True when preparation succeeded (or there was nothing to
    prepare). On failure the error is already reported to ``result_path``
    and False is returned, so the worker can exit and the parent records a
    failed fold.
    """
    prepare = getattr(estimator, "prepare", None)
    if prepare is None:
        return True
    try:
        _invoke_prepare(prepare, load_model=True, place_on_device=True)
        return True
    except Exception as e:
        _write_result(result_path, {
            "error": f"preparation failed: {type(e).__name__}: {e}"})
        return False


def _score_fold_worker(result_path, ready_path, estimator, X_tr, y_tr, X_te,
                       y_te, scoring, collect_best_params):
    """Fork worker body: prepare, run the fold, write the payload.

    Starts its own session (``os.setsid``) as the very first act, so the worker
    — and everything it later spawns (the estimator's own multiprocessing
    children, subprocesses) — belongs to a process group whose id is the
    worker's pid, which is exactly what the parent's deadline kill targets.
    (``multiprocessing.Process`` has no ``preexec_fn`` hook; doing it here is
    safe because the parent cannot reach a kill decision before its first
    100 ms poll, by which time the worker is long past ``os.setsid``.)

    Phase 1 is the explicit preparation stage (model load + device
    placement); the parent budgets it separately from training. Once it has
    succeeded, the worker writes ``ready_path`` (the training deadline starts
    only then). As before it always writes a result (even on failure) so the
    parent can distinguish "the fold failed" from "the worker was killed by
    the time limit" (the latter leaves no result file).

    Once the result is durably on disk, the worker reaps its own process
    group and exits via ``os._exit`` without running interpreter-shutdown
    finalizers. Estimators with inner multiprocessing (e.g. GridSearchCV with
    ``n_jobs > 1``) leave a loky executor behind, and loky's teardown can
    hang on recent joblib versions — the worker would sit in interpreter
    shutdown, still burning CPU with its parallel children, until the parent
    reaped it at the deadline. The fold's work is already done at that point,
    so the worker kills its own group (its pid is the group id — it called
    ``os.setsid``) and exits immediately.
    """
    try:
        os.setsid()
        is_group_leader = True
    except OSError:
        is_group_leader = False
    if _worker_prep_phase(estimator, result_path):
        _write_result(ready_path, {"ready": True})
        payload = _run_fold(estimator, X_tr, y_tr, X_te, y_te, scoring,
                            collect_best_params)
        _write_result(result_path, payload)
    if is_group_leader:
        with contextlib.suppress(OSError):
            os.killpg(os.getpgrp(), signal.SIGKILL)
    os._exit(0)


def _write_result(path, payload):
    """Atomically write the fold's result payload as a pickle to ``path``.

    The write goes to a temporary file that is fsync'ed and then moved into
    place with ``os.replace``, so a reader never observes a partial file.
    """
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _read_result(path):
    """Read a fold's result payload; return None if it is unreadable."""
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception:
        return None


def _write_payload(path, payload):
    """Atomically write the fold payload (estimator + data) with cloudpickle.

    Unlike ``_write_result``, this handoff carries the estimator object
    itself, which on non-POSIX platforms runs in a *fresh* interpreter:
    a custom estimator or transformer defined in the calling script's
    ``__main__`` is not importable there, so plain pickle cannot
    reconstruct it — cloudpickle can. The write goes to a temporary file
    that is fsync'ed and then moved into place, as in ``_write_result``.
    """
    import cloudpickle
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as f:
        cloudpickle.dump(payload, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _read_payload(path):
    """Read a fold payload written by ``_write_payload``; return None if
    unreadable. cloudpickle also reads plain pickles, so a payload written
    before this mechanism (or by plain pickle) stays compatible."""
    import cloudpickle
    try:
        with open(path, "rb") as f:
            return cloudpickle.load(f)
    except Exception:
        return None


def _died_without_reporting(exit_code) -> str:
    """Reason for a fold whose worker exited without writing a result file."""
    return f"worker process exited without reporting (exit code {exit_code})"


def _timeout_reason_prep(time_limit: int) -> str:
    """Reason for a fold killed in its preparation phase (own budget)."""
    return (f"preparation exceeded its budget of "
            f"{_PREP_BUDGET_FACTOR * time_limit}s "
            f"({_PREP_BUDGET_FACTOR}x the per-fold limit of "
            f"{time_limit}s); worker process tree terminated")


def _timeout_reason_fold(time_limit: int) -> str:
    """Reason for a fold killed at its per-fold training deadline."""
    return (f"exceeded per-fold deadline of {time_limit}s; "
            "worker process tree terminated")


def _result_outcome(payload):
    """``(status, reason)`` for a fold result payload; None is unreadable."""
    if payload is None:
        return "failed", "worker wrote an unreadable result file"
    if "error" in payload:
        return "failed", payload["error"]
    return "ok", ""


def _group_members(pgid: int):
    """Processes in process group ``pgid`` as ``{pid: state}`` (Linux /proc).

    ``state`` is the third field of ``/proc/<pid>/stat`` — notably ``"Z"``
    for a zombie (dead, not yet reaped). Returns ``None`` when /proc is
    unavailable (non-Linux POSIX) and group membership cannot be determined.
    Zombies are included: an unreaped process still occupies its group
    until it is reaped.
    """
    try:
        entries = os.listdir("/proc")
    except OSError:
        return None
    members = {}
    for entry in entries:
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat", "rb") as f:
                stat = f.read()
            # Format: "pid (comm) state ppid pgrp ...". comm may contain
            # spaces and parentheses, so split off everything after the last
            # ')': fields are then state ppid pgrp ...
            fields = stat.rsplit(b")", 1)[1].split()
            pgrp = int(fields[2])
        except (OSError, IndexError, ValueError):
            continue
        if pgrp == pgid:
            members[int(entry)] = fields[0].decode("ascii")
    return members


def _group_has_live_members(members) -> bool:
    """Whether the group holds any process that is still running.

    Zombies (and the transient dead states ``x``/``X``) are dead: no signal
    can interrupt them, so they are not remaining *work* — they merely
    wait to be reaped by whoever parents them.
    """
    return any(state not in ("Z", "x", "X") for state in members.values())


def _kill_fork_tree(proc, grace: float = 5.0) -> None:
    """Terminate a forked fold worker and its whole process tree (POSIX).

    The worker's pid is its own process-group id (it called ``os.setsid`` as
    its first act), so group signals reach the worker *and* everything it
    spawned — the estimator's own multiprocessing children and subprocesses.

    The escalation is driven by *group membership*, not by the worker's own
    liveness: a worker that dies on SIGTERM — or crashes — while a
    descendant ignores SIGTERM still gets the SIGKILL escalation, and a
    worker that has already exited cannot suppress the cleanup.

    Membership is read with process states: a group with no members is
    never signaled (a recycled group id could hit an unrelated process),
    and a group whose only members are zombies — dead, unreaped orphans
    that a container's non-reaping PID 1 never collects — is signaled but
    not waited on, since no signal can reach a zombie and we cannot reap
    a process that is not our child. Safe to call after the tree is
    already gone (the normal-completion path does exactly that): it is a
    cheap no-op then.
    """
    pgid = proc.pid
    members = _group_members(pgid)
    if members is None:
        # No /proc (non-Linux POSIX): membership cannot be checked; keep the
        # legacy worker-liveness-based escalation as the only signal we can
        # make.
        if proc.is_alive():
            with contextlib.suppress(ProcessLookupError):
                os.killpg(pgid, signal.SIGTERM)
            proc.join(grace)
            if proc.is_alive():
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(pgid, signal.SIGKILL)
            proc.join(10)
        else:
            proc.join()
        return
    if not members:
        # The group is already empty: nothing to signal (signaling a
        # recycled group id could hit an unrelated process); just reap the
        # direct child if it is still pending.
        proc.join(10)
        return
    # The group is occupied (live or zombie members), so its id is ours:
    # signaling it is safe.
    with contextlib.suppress(ProcessLookupError):
        os.killpg(pgid, signal.SIGTERM)
    # Reap the direct child — the sole group member we can reap.
    proc.join(grace)
    # While any member of the group is still *running* — regardless of the
    # worker's own exit state — wait it out, then escalate to SIGKILL. A
    # group whose only members are zombies has no work left, so the wait
    # ends there (waiting on it would burn the full grace + post-kill
    # windows, ~15 s per affected fold).
    deadline = time.monotonic() + grace
    members = _group_members(pgid)
    while (members and _group_has_live_members(members)
           and time.monotonic() < deadline):
        time.sleep(0.05)
        members = _group_members(pgid)
    if members and _group_has_live_members(members):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(pgid, signal.SIGKILL)
        # Wait for the group to actually go quiet: members we do not parent
        # are reaped by init (a container needs --init for that; without
        # it they stay zombies and the check below ends the wait).
        deadline = time.monotonic() + 10.0
        members = _group_members(pgid)
        while (members and _group_has_live_members(members)
               and time.monotonic() < deadline):
            time.sleep(0.05)
            members = _group_members(pgid)
    with contextlib.suppress(Exception):
        proc.join(10)


# ---------------------------------------------------------------------------
# Windows job-object workers
# ---------------------------------------------------------------------------
# A worker launched inside a job object with
# JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE drags its entire process tree down
# when the job handle is closed — including descendants that survive a
# crashed worker, which ``taskkill /F /T`` can no longer reach once the
# worker itself is gone. The worker is created SUSPENDED and assigned to
# the job before its main thread resumes, so no descendant it spawns can
# ever be outside the job. On POSIX the scorer forks instead; none of
# this is used there.

_STILL_ACTIVE = 259
_CREATE_SUSPENDED = 0x00000004
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9


class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_longlong),
        ("PerJobUserTimeLimit", ctypes.c_longlong),
        ("LimitFlags", ctypes.c_uint32),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", ctypes.c_uint32),
        ("Affinity", ctypes.c_ulonglong),
        ("PriorityClass", ctypes.c_uint32),
        ("SchedulingClass", ctypes.c_uint32),
    ]


class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
        # IO_COUNTERS: six 64-bit counters (read/write/other operation and
        # transfer counts). SetInformationJobObject validates the full 144
        # byte x64 layout; a shorter struct fails with ERROR_BAD_LENGTH.
        ("IoInfo", ctypes.c_uint64 * 6),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class _STARTUPINFOW(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("lpReserved", ctypes.c_wchar_p),
        ("lpDesktop", ctypes.c_wchar_p),
        ("lpTitle", ctypes.c_wchar_p),
        ("dwX", ctypes.c_uint32),
        ("dwY", ctypes.c_uint32),
        ("dwXSize", ctypes.c_uint32),
        ("dwYSize", ctypes.c_uint32),
        ("dwXCountChars", ctypes.c_uint32),
        ("dwYCountChars", ctypes.c_uint32),
        ("dwFillAttribute", ctypes.c_uint32),
        ("dwFlags", ctypes.c_uint32),
        ("wShowWindow", ctypes.c_uint16),
        ("cbReserved2", ctypes.c_uint16),
        ("lpReserved2", ctypes.c_void_p),
        ("hStdInput", ctypes.c_void_p),
        ("hStdOutput", ctypes.c_void_p),
        ("hStdError", ctypes.c_void_p),
    ]


class _PROCESS_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("hProcess", ctypes.c_void_p),
        ("hThread", ctypes.c_void_p),
        ("dwProcessId", ctypes.c_uint32),
        ("dwThreadId", ctypes.c_uint32),
    ]


class JobProcess:
    """A fold worker running in a kill-on-close Windows job object.

    Exposes the subset of the ``subprocess.Popen`` interface the fold
    loops use (``pid``, ``poll()``, ``wait(timeout)``, ``returncode``)
    plus ``terminate_tree()``: closing the job handle kills the worker
    *and* every descendant in it, whether or not the worker itself is
    still alive.

    Handle ownership: the job and process handles are each closed at most
    once and invalidated (set to ``None``) the moment they are closed.
    After a close the kernel may re-issue that value for an unrelated
    object, so no wait, query, or close may touch a released value —
    which is what makes repeated ``terminate_tree()`` calls (the fold
    deadline and the ``finally`` block both make one) safe no-ops.
    """

    def __init__(self, k32, job, h_process, pid):
        self._k32 = k32
        self._job = job
        self._h_process = h_process
        # Serializes the release transition in case terminate_tree is ever
        # called from more than one thread (e.g. atexit cleanup racing a
        # straggling fold thread); today all calls come from the fold's
        # own thread, but the invariant is "each handle closed at most
        # once" regardless.
        self._release_lock = threading.Lock()
        self.pid = pid
        self.returncode = None

    def _poll_once(self):
        if self.returncode is not None or self._h_process is None:
            return
        if self._k32.WaitForSingleObject(self._h_process, 0) == 0:  # WAIT_OBJECT_0
            code = ctypes.c_ulong()
            if self._k32.GetExitCodeProcess(self._h_process, ctypes.byref(code)):
                self.returncode = 0 if code.value == _STILL_ACTIVE else code.value

    def poll(self):
        self._poll_once()
        return self.returncode

    def wait(self, timeout=None):
        if self._h_process is None:
            # Handle already released: report what we know, touch no kernel
            # object (its value may belong to something else now).
            return self.returncode
        ms = 0xFFFFFFFF if timeout is None else max(0, int(timeout * 1000))
        if self._k32.WaitForSingleObject(self._h_process, ms) != 0:  # not exited
            raise subprocess.TimeoutExpired(cmd=f"pid {self.pid}", timeout=timeout)
        self._poll_once()
        return self.returncode

    def terminate_tree(self, timeout: float = 30.0) -> None:
        """Kill the worker and its whole tree; wait for the exit (bounded).

        Closing the job handle is the kill: with
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE the kernel terminates every
        process in the job. Idempotent: each owned handle is closed at
        most once and invalidated immediately, so once released, repeated
        calls do nothing.
        """
        with self._release_lock:
            if self._job is None and self._h_process is None:
                return  # released already
            if self._job is not None:
                self._k32.CloseHandle(self._job)
                self._job = None
            if self._h_process is not None:
                with contextlib.suppress(subprocess.TimeoutExpired):
                    self.wait(timeout)
                self._k32.CloseHandle(self._h_process)
                self._h_process = None


def _launch_job_process(cmd):
    """Launch ``cmd`` as a fold worker inside a new kill-on-close job.

    The worker starts suspended and is assigned to the job before its
    main thread resumes, so every process it spawns is in the job from
    birth. Raises ``OSError`` when the job or the worker cannot be set
    up; the caller then reports the fold as failed rather than degrading
    to a worker whose descendants nothing would own.
    """
    if os.name != "nt":
        raise OSError("job-object workers require Windows (POSIX folds fork)")
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = ctypes.c_void_p
    job = k32.CreateJobObjectW(None, None)
    if not job:
        raise OSError(f"CreateJobObjectW failed (error {ctypes.get_last_error()})")
    try:
        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not k32.SetInformationJobObject(
                job, _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                ctypes.byref(info), ctypes.sizeof(info)):
            raise OSError(f"SetInformationJobObject failed (error {ctypes.get_last_error()})")
        si = _STARTUPINFOW()
        si.cb = ctypes.sizeof(si)
        pi = _PROCESS_INFORMATION()
        if not k32.CreateProcessW(None, subprocess.list2cmdline(cmd), None, None,
                                  False, _CREATE_SUSPENDED, None, None,
                                  ctypes.byref(si), ctypes.byref(pi)):
            raise OSError(f"CreateProcessW failed (error {ctypes.get_last_error()})")
        if not k32.AssignProcessToJobObject(job, pi.hProcess):
            # The worker is still suspended and not in the job yet: end it
            # so it cannot run without an owner, then release its handles.
            k32.TerminateProcess(pi.hProcess, 1)
            k32.CloseHandle(pi.hProcess)
            k32.CloseHandle(pi.hThread)
            raise OSError(f"AssignProcessToJobObject failed (error {ctypes.get_last_error()})")
    except OSError:
        # Release only what was acquired so far: the job handle (the
        # process/thread handles, if created, are closed in the failure
        # branch above).
        k32.CloseHandle(job)
        raise
    k32.ResumeThread(pi.hThread)
    k32.CloseHandle(pi.hThread)
    return JobProcess(k32, job, pi.hProcess, pi.dwProcessId)


def _run_fold_posix(estimator, X_tr, y_tr, X_te, y_te, scoring, time_limit,
                    collect_best_params, result_path, ready_path, key):
    """POSIX fold: non-daemon fork worker in its own session; result via file.

    The worker is *not* a daemon, so the estimator is free to spawn its own
    multiprocessing children (CPython forbids daemon processes from having
    children, which is what broke inner parallelism before). It starts its
    own session, so on timeout the parent can terminate the whole process
    group, not just the direct child.

    Two phases, two budgets: the worker's preparation stage (model load +
    device placement) gets its own window of ``_PREP_BUDGET_FACTOR *
    time_limit`` seconds, and the per-fold training deadline starts only
    when the worker reports ready — so an expensive load is never charged
    against the training budget, yet a hung preparation is still bounded.
    """
    ctx = multiprocessing.get_context("fork")
    proc = ctx.Process(
        target=_score_fold_worker,
        args=(str(result_path), str(ready_path), estimator, X_tr, y_tr,
              X_te, y_te, scoring, collect_best_params),
        daemon=False,
    )
    proc.start()
    _ACTIVE_FOLDS[key] = {"kind": "fork", "proc": proc, "pid": proc.pid}
    try:
        # Phase 1: preparation, under its own budget.
        deadline = time.monotonic() + _PREP_BUDGET_FACTOR * time_limit
        while True:
            # A result file implies preparation is over (failed, with the
            # error already reported) — phase 2 reads it.
            if result_path.exists() or ready_path.exists():
                break
            if not proc.is_alive():
                proc.join()
                return None, "failed", _died_without_reporting(proc.exitcode)
            if time.monotonic() >= deadline:
                _kill_fork_tree(proc)
                return None, "timeout", _timeout_reason_prep(time_limit)
            time.sleep(0.1)
        # Phase 2: training, under the per-fold deadline.
        deadline = time.monotonic() + time_limit
        while True:
            if result_path.exists():
                # The fold's work is done (result durably on disk); the worker
                # should be exiting now (it reaps itself). Wait for the exit
                # only as long as the fold's deadline allows — the per-fold
                # time limit is a hard wall-clock bound, and a worker stuck in
                # interpreter shutdown must not extend the fold's wall time.
                # The finally block reaps whatever is still alive.
                proc.join(timeout=max(0.0, deadline - time.monotonic()))
                payload = _read_result(result_path)
                status, reason = _result_outcome(payload)
                return payload, status, reason
            if not proc.is_alive():
                proc.join()
                # The worker may have written its result between our last file
                # check and its exit; honor it rather than reporting a false
                # failure.
                if result_path.exists():
                    payload = _read_result(result_path)
                    if payload is not None:
                        status, reason = _result_outcome(payload)
                        return payload, status, reason
                return None, "failed", _died_without_reporting(proc.exitcode)
            if time.monotonic() >= deadline:
                _kill_fork_tree(proc)
                return None, "timeout", _timeout_reason_fold(time_limit)
            time.sleep(0.1)
    finally:
        _ACTIVE_FOLDS.pop(key, None)
        # Safety net: the fold's tree must never outlive the call. This is
        # unconditional (not gated on the worker being alive): a worker that
        # already exited while a descendant survived still needs cleanup,
        # and on normal completion it is a cheap no-op.
        _kill_fork_tree(proc)


def _run_fold_windows(estimator, X_tr, y_tr, X_te, y_te, scoring, time_limit,
                      collect_best_params, workdir, result_path, ready_path,
                      key):
    """Non-POSIX fold (Windows): fresh interpreter worker, result via file.

    The fold inputs are pickled to a payload file and the worker runs as
    ``python -m tabmini.analysis._fold_runner <payload> <result> <ready>``
    inside a kill-on-close job object: terminating the fold closes the job,
    which kills the worker and *every* descendant in it — on timeout, on a
    crashed worker, on any exit path — so the time limit is a hard limit and
    no training process can outlive the fold. There is no in-process
    fallback that would let the work keep running in the parent.

    Two phases, two budgets (as in ``_run_fold_posix``): the worker's
    preparation stage (its own model load, in a fresh interpreter that cannot
    inherit the parent's model cache) gets its own window of
    ``_PREP_BUDGET_FACTOR * time_limit`` seconds, and the per-fold training
    deadline starts only when the worker reports ready.
    """
    payload_path = workdir / "payload.pkl"
    try:
        _write_payload(payload_path, {
            "estimator": estimator,
            "X_tr": X_tr, "y_tr": y_tr, "X_te": X_te, "y_te": y_te,
            "scoring": scoring,
            "collect_best_params": collect_best_params,
        })
    except Exception as e:
        return None, "failed", (
            f"could not serialize the fold payload (estimator type "
            f"{type(estimator).__name__}): {e}"
        )
    cmd = [sys.executable, "-m", "tabmini.analysis._fold_runner",
           str(payload_path), str(result_path), str(ready_path)]
    try:
        proc = _launch_job_process(cmd)
    except OSError as e:
        return None, "failed", (
            f"could not launch the fold worker in a job object: {e}"
        )
    _ACTIVE_FOLDS[key] = {"kind": "subprocess", "proc": proc, "pid": proc.pid}
    try:
        # Phase 1: preparation, under its own budget.
        deadline = time.monotonic() + _PREP_BUDGET_FACTOR * time_limit
        while True:
            # A result file implies preparation is over (failed, with the
            # error already reported) — phase 2 reads it.
            if result_path.exists() or ready_path.exists():
                break
            if proc.poll() is not None:
                return None, "failed", _died_without_reporting(proc.returncode)
            if time.monotonic() >= deadline:
                proc.terminate_tree()
                return None, "timeout", _timeout_reason_prep(time_limit)
            time.sleep(0.1)
        # Phase 2: training, under the per-fold deadline.
        deadline = time.monotonic() + time_limit
        while True:
            if result_path.exists():
                # The fold's work is done (result durably on disk); wait for
                # the worker's exit only as long as the fold's deadline
                # allows — the per-fold time limit is a hard wall-clock bound
                # (the finally block reaps whatever is still alive). A worker
                # that writes its result but does not shut down before the
                # deadline is still a deadline violation: apply the deadline
                # policy (kill the tree, record a timeout) instead of letting
                # the wait's TimeoutExpired abort the whole comparison.
                try:
                    proc.wait(timeout=max(0.0, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    proc.terminate_tree()
                    return None, "timeout", _timeout_reason_fold(time_limit)
                payload = _read_result(result_path)
                status, reason = _result_outcome(payload)
                return payload, status, reason
            if proc.poll() is not None:
                if result_path.exists():
                    payload = _read_result(result_path)
                    if payload is not None:
                        status, reason = _result_outcome(payload)
                        return payload, status, reason
                return None, "failed", _died_without_reporting(proc.returncode)
            if time.monotonic() >= deadline:
                proc.terminate_tree()
                return None, "timeout", _timeout_reason_fold(time_limit)
            time.sleep(0.1)
    finally:
        _ACTIVE_FOLDS.pop(key, None)
        # Unconditional: closing the job kills the whole tree whether or
        # not the worker itself is alive — a crashed worker's descendants
        # are the case taskkill could not cover. On normal completion the
        # tree is already gone, so this is a cheap no-op.
        proc.terminate_tree()


def _run_fold_subprocess(estimator, X_tr, y_tr, X_te, y_te, scoring, time_limit,
                         collect_best_params=False, key="fold"):
    """Run one CV fold in an isolated worker process with a hard wall-clock limit.

    Returns ``(payload, status, reason)`` with ``status`` in
    ``{"ok", "timeout", "failed"}``:

    * ``ok``      – ``payload`` is the fold's score dict;
    * ``timeout`` – the per-fold deadline was reached and the worker's whole
      process tree was terminated;
    * ``failed``  – the worker reported an exception, or died without
      reporting (interpreter crash, OOM kill, ...).

    Handoff is via *files* (pickles, atomic replace) written by the worker:
    a ``ready`` file marks the end of the worker's preparation stage (model
    load + device placement, budgeted separately from training), and a
    result file carries the fold's outcome. There is no multiprocessing
    queue, so a large result payload can never deadlock the transfer, and a
    worker that is killed before it can report is trivially detectable (no
    file).
    """
    workdir = Path(tempfile.mkdtemp(prefix="tabmini_fold_"))
    result_path = workdir / "result.pkl"
    ready_path = workdir / "ready.pkl"
    try:
        if os.name == "posix":
            return _run_fold_posix(
                estimator, X_tr, y_tr, X_te, y_te, scoring, time_limit,
                collect_best_params, result_path, ready_path, key)
        return _run_fold_windows(
            estimator, X_tr, y_tr, X_te, y_te, scoring, time_limit,
            collect_best_params, workdir, result_path, ready_path, key)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def _terminate_active_fold(state) -> None:
    proc = state["proc"]
    if state["kind"] == "subprocess":
        # Unconditional: the job owns the tree, and closing it kills
        # everything in it, worker alive or not.
        proc.terminate_tree()
    else:
        # Unconditional: _kill_fork_tree handles an already-terminated
        # worker (group-membership driven, safe no-op on an empty group).
        _kill_fork_tree(proc)


def _cleanup_active_folds() -> None:
    """Terminate any fold trees that are still running at interpreter exit."""
    for key, state in list(_ACTIVE_FOLDS.items()):
        _terminate_active_fold(state)
        _ACTIVE_FOLDS.pop(key, None)


atexit.register(_cleanup_active_folds)


def _prepare_model(estimator, scope, label, diagnostics, dataset_name=""):
    """Run the estimator's model-preparation stage in the parent process.

    Checkpoint-based methods (HyperFast) download their pretrained model and
    (on POSIX) load it before they can fit; TabPFN's preparation stage is an
    authenticated hosted-API preflight (no local model, no download). That is
    a *separate stage* from training: it happens once per method here, in the
    parent, before any CV fold starts, so neither the download nor the model
    load nor the preflight is charged against a fold's time budget. Methods
    without a ``prepare`` attribute have nothing to prepare.

    ``place_on_device=False``: the parent never moves the model onto the
    training device — that would initialize CUDA in this process, and a later
    fork of it (the fold worker) would be a fork-after-CUDA. Device placement
    happens in the worker's preparation phase instead. ``load_model`` is left
    to the estimator's platform default: on POSIX the parent keeps a CPU copy
    for the fork workers to inherit (copy-on-write), on other platforms the
    parent only guarantees the checkpoint file and each fresh worker loads
    its own copy in its preparation phase — no unnecessary parent copy.

    Returns True on success. On failure a diagnostic row is recorded (when
    ``diagnostics`` is given) and False is returned, so the caller can score
    the method NaN instead of letting the download re-fire inside a fold
    worker.
    """
    prepare = getattr(estimator, "prepare", None)
    if prepare is None:
        return True
    try:
        _invoke_prepare(prepare, load_model=None, place_on_device=False)
        return True
    except Exception as e:
        if diagnostics is not None:
            diagnostics.append((dataset_name, scope, label, "prep", "failed",
                                f"model preparation failed: {type(e).__name__}: {e}"))
        return False


def _score_estimator_folds(estimator, X, y, cv, scoring, time_limit,
                           collect_best_params=False, label="estimator",
                           scope="baseline", diagnostics=None, dataset_name=""):
    """Score each CV fold of ``estimator`` in its own worker process.

    Folds run sequentially — exactly one worker at a time — each with a
    per-fold wall-clock budget of ``time_limit`` seconds. The estimator's own
    ``n_jobs`` controls *inner* parallelism inside the worker; the two levels
    are independent: there is no parallelism across folds, so the worst-case
    wall time for a method is ``n_folds * time_limit`` plus overhead.

    A timed-out or failed fold is recorded as ``np.nan`` — never as a
    fabricated score — and the benchmark continues with the remaining folds.
    Every outcome (ok / timeout / failed) is appended to ``diagnostics``
    (when given) with its reason; reasons are stored separately and are never
    encoded into the scores.

    Returns ``(test_folds, train_folds, best_params_by_fold)`` where the first
    two are lists of per-fold scores (``np.nan`` for timed-out or failed
    folds) and the third is a list of ``(test_score, best_params_or_None)``
    for the folds that completed.
    """
    test_folds, train_folds, best_params_by_fold = [], [], []
    for fold_idx, (train_idx, test_idx) in enumerate(check_cv(cv, y, classifier=True).split(X, y)):
        key = f"{label} fold {fold_idx + 1}"
        payload, status, reason = _run_fold_subprocess(
            estimator,
            X[train_idx], y[train_idx],
            X[test_idx], y[test_idx],
            scoring,
            time_limit,
            collect_best_params=collect_best_params,
            key=key,
        )
        if diagnostics is not None:
            diagnostics.append((dataset_name, scope, label, fold_idx + 1, status, reason))
        if status == "timeout":
            print(f"[{label}] fold {fold_idx + 1} timed out (> {time_limit}s); worker process tree terminated; recording NaN for this fold")
            test_folds.append(np.nan)
            train_folds.append(np.nan)
        elif status == "failed":
            print(f"[{label}] fold {fold_idx + 1} failed. Reason: {reason}; recording NaN for this fold")
            test_folds.append(np.nan)
            train_folds.append(np.nan)
        else:
            test_folds.append(payload["test_score"])
            train_folds.append(payload["train_score"])
            best_params_by_fold.append((payload["test_score"], payload["best_params"]))
    return test_folds, train_folds, best_params_by_fold


def _get_train_and_test_score_per_estimator_on(
        X, y, working_dir, cv, scoring, time_limit, methods, device, n_jobs,
        kwargs_per_classifier, diagnostics=None, dataset_name="",
        estimator_base_path=None
) -> dict[str, tuple[float, float]]:
    """Score each registered baseline method on (X, y) with per-fold time limits.

    ``n_jobs`` is kept for API compatibility: the folds are sequential workers,
    so it no longer controls anything here (see ``_score_estimator_folds``).

    ``estimator_base_path`` (default: ``working_dir``) is the base path the
    baseline estimators are constructed with — the location of their model
    checkpoints. Pointing it at a directory that outlives the run (e.g. a
    cache dir on a mounted volume in the container runs) makes a valid
    checkpoint downloaded by one run reusable by the next.

    Timed-out, failed, or skipped methods get ``(nan, nan)`` — never a
    fabricated zero — so downstream aggregation cannot mistake an unscorable
    method for a real score of 0.
    """
    # lower and strip the method names
    methods = {method.lower().strip() for method in methods}

    X = np.asarray(X)
    y = np.asarray(y)

    results = {}
    for method, estimator in get_estimators_with(
        Path(estimator_base_path) if estimator_base_path is not None else Path(working_dir),
        time_limit, device, kwargs_per_classifier, methods=methods
    ).items():
        if not is_valid_time_limit(method, time_limit):
            print(f"Skipping {method} due to time limit (score will be NaN)")
            if diagnostics is not None:
                diagnostics.append((dataset_name, "baseline", method, "", "skipped",
                                    "time limit below method minimum"))
            results[method] = (np.nan, np.nan)
            continue

        # Model-preparation stage (checkpoint download/load, or the
        # hosted-API preflight for TabPFN) in the parent, outside the per-fold
        # budgets. On failure the method is scored NaN and the benchmark
        # continues with the remaining methods.
        if not _prepare_model(estimator, "baseline", method, diagnostics, dataset_name):
            print(f"[{method}] model preparation failed; recording NaN (see diagnostics)")
            results[method] = (np.nan, np.nan)
            continue

        print(f"Testing {method}")

        test_folds, train_folds, _ = _score_estimator_folds(
            estimator, X, y, cv, scoring, time_limit,
            label=method, scope="baseline", diagnostics=diagnostics,
            dataset_name=dataset_name,
        )
        results[method] = (float(np.mean(test_folds)), float(np.mean(train_folds)))

    return results


def _best_params_row(best_params) -> dict:
    """Flatten a ``best_params_`` dict into a single CSV row.

    Scalars are stored as-is; tuples, lists, and dicts (e.g.
    ``hidden_layer_sizes=(10, 20)``) are JSON-serialized. One parameter dict
    therefore always produces exactly one row instead of raising a
    length-mismatch error in ``pd.DataFrame``.
    """
    row = {}
    for name, value in best_params.items():
        if value is None or isinstance(value, (str, int, float, bool)):
            row[name] = value
        elif isinstance(value, np.generic):
            row[name] = value.item()
        else:
            row[name] = json.dumps(value, default=str)
    return row


def compare(
        method_name,
        estimator,
        dataset,
        working_directory,
        scoring_method,
        cv,
        time_limit,
        methods,
        device,
        kwargs_per_classifier,
        n_jobs=-1,
        estimator_base_path=None
):
    """Compare the subject estimator against the registered baselines per dataset.

    Every CV fold — baselines and subject alike — runs in its own isolated
    worker process (non-daemon fork on POSIX, a fresh interpreter on
    non-POSIX platforms) with a per-fold wall-clock budget of ``time_limit``
    seconds. On timeout the worker's *entire process tree* is terminated, so
    the underlying training actually stops. A timed-out or failed fold is
    recorded as NaN, and a NaN in any fold makes the dataset-level score NaN;
    failed execution is never reported as a valid score.

    Targets must have exactly two unique values; anything else is rejected
    with a ``ValueError`` instead of being silently binarized.

    ``estimator_base_path`` (default: ``working_directory``) is the base path
    the baseline estimators are constructed with — where their model
    checkpoints live. Pointing it at a directory that outlives the run (e.g.
    a shared cache dir on a mounted volume in the container runs) makes a
    valid checkpoint downloaded by one run reusable by the next.

    Side effects in ``working_directory``:

    * ``score_diagnostics_{time_limit}s.csv`` — one row per fold outcome and
      skip (dataset, scope, method, fold, status, reason); the *only* place
      where timeout/failure/skip reasons are stored;
    * ``best_params_{method}_{dataset}_{time_limit}s.csv`` — the subject's
      tuned hyperparameters of its best-scoring fold, one row (non-scalar
      values JSON-serialized).

    Returns a dict shaped like ``{dataset: {method: (test_score, train_score)}}``.
    """
    try:
        get_scorer(scoring_method)
    except ValueError as e:
        raise ValueError(f"Unknown scoring method '{scoring_method}'.") from e

    if not is_sklearn_compatible(estimator, scoring_method):
        raise ValueError(
            f"Subject estimator '{type(estimator).__name__}' is not compatible with scoring "
            f"'{scoring_method}': it must implement 'fit' plus at least one of "
            f"{required_response_methods(scoring_method)}."
        )

    working_directory = Path(working_directory)
    working_directory.mkdir(parents=True, exist_ok=True)

    # One row per fold outcome and skip:
    # (dataset, scope, method, fold, status, reason)
    diagnostics: list[tuple] = []

    results = {}
    for dataset_name, (X, y) in dataset.items():
        print(f"Comparing {method_name} on {dataset_name}")

        y = np.asarray(y)
        n_unique = len(np.unique(y))
        if n_unique != 2:
            raise ValueError(
                f"Dataset '{dataset_name}': target has {n_unique} unique values; "
                f"TabMini only supports binary classification targets."
            )

        # We need to make sure our target is in the right format, that means [0, 1].
        y = (y == y.max()).astype(int)

        X = np.asarray(X)

        # Check how our estimators perform on the dataset
        # result is a dictionary shaped like {method_name: (test_score, train_score)}
        results_for_dataset: dict[str, tuple[float, float]] = _get_train_and_test_score_per_estimator_on(
            X,
            y,
            working_dir=working_directory,
            cv=cv,
            scoring=scoring_method,
            time_limit=time_limit,
            methods=methods,
            device=device,
            n_jobs=n_jobs,
            kwargs_per_classifier=kwargs_per_classifier,
            diagnostics=diagnostics,
            dataset_name=dataset_name,
            estimator_base_path=estimator_base_path,
        )

        # Compare the given estimator with the predefined ones. The subject runs
        # through the same per-fold worker loop as the baselines (collecting its
        # tuned hyperparameters), so a subject failure yields NaN folds instead of
        # crashing the whole benchmark.
        print(f"Testing {method_name}")
        if not _prepare_model(estimator, "subject", method_name, diagnostics, dataset_name):
            print(f"[{method_name}] model preparation failed; recording NaN (see diagnostics)")
            n_folds = sum(1 for _ in check_cv(cv, y, classifier=True).split(X, y))
            test_folds = [np.nan] * n_folds
            train_folds = [np.nan] * n_folds
            best_params_by_fold = []
        else:
            test_folds, train_folds, best_params_by_fold = _score_estimator_folds(
                estimator, X, y, cv, scoring_method, time_limit,
                collect_best_params=True, label=method_name, scope="subject",
                diagnostics=diagnostics, dataset_name=dataset_name,
            )
        results_for_dataset[method_name] = (float(np.mean(test_folds)), float(np.mean(train_folds)))

        # And get ready to return
        results[dataset_name] = results_for_dataset

        # Addendum: Save the tuned hyperparameters per dataset + method + time budget
        # (the file name carries all three, so different runs never overwrite each
        # other). Only folds that completed with a usable score and real
        # best_params_ are candidates; the highest test score wins. The dict is
        # stored as a single row with non-scalar values JSON-serialized, so a
        # persistence failure (e.g. a non-writable directory) cannot turn the
        # computed scores into an exception that loses the results.
        candidates = [
            (score, best_params)
            for score, best_params in best_params_by_fold
            if not np.isnan(score) and best_params is not None
        ]
        if candidates:
            _, best_params = max(candidates, key=lambda item: item[0])
            filename = f"best_params_{method_name}_{dataset_name}_{time_limit}s.csv"
            try:
                pd.DataFrame([_best_params_row(best_params)]).to_csv(
                    working_directory / filename, index=False
                )
            except OSError as e:
                print(f"WARNING: could not persist best_params to "
                      f"'{working_directory / filename}': {e} (scores are kept)")

    # Diagnostics are stored separately from the scores: one row per fold
    # outcome and skip, so a timeout/failure/skip reason is never encoded in
    # (or disguised as) a numeric score. Every row names its dataset, so a
    # failure maps unambiguously to its result (method+fold alone is not
    # enough: diagnostics accumulate across datasets).
    pd.DataFrame(
        diagnostics,
        columns=["dataset", "scope", "method", "fold", "status", "reason"],
    ).to_csv(working_directory / f"score_diagnostics_{time_limit}s.csv", index=False)

    return results
