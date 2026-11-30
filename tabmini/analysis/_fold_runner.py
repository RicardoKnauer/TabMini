"""Worker entry point that runs one CV fold in a fresh process (non-POSIX).

On POSIX platforms ``tabmini.analysis.scorer`` uses forked workers that inherit
the fold's inputs. On non-POSIX platforms (Windows) the scorer instead launches
a fresh interpreter per fold::

    python -m tabmini.analysis._fold_runner <payload.pkl> <result.pkl> [<ready.pkl>]

The payload is a cloudpickled dict with the keys ``estimator``, ``X_tr``,
``y_tr``, ``X_te``, ``y_te``, ``scoring``, ``collect_best_params`` — a
cloudpickle, because it may carry a custom estimator or transformer defined
in the calling script's ``__main__``, which plain pickle cannot reconstruct
in this fresh interpreter (plain pickles are also read). The worker runs two
phases:

1. **Preparation** — if the estimator has a ``prepare`` method, it is called
   with ``load_model=True, place_on_device=True``: a fresh interpreter cannot
   inherit the parent's model cache, so the worker performs its own (explicit)
   model load and device placement here, *outside* the training deadline the
   parent applies to phase 2. On failure the error is written to the result
   file and the worker exits. When a ready path was given, a ``ready`` file is
   written once preparation has succeeded — the parent starts the per-fold
   training deadline only when it sees it.
2. **Training** — the fold itself (clone, fit, score).

The worker *always* writes a pickled result dict to the result path — the
score payload on success, or ``{"error": ...}`` on failure — so the parent can
distinguish a failed fold from one that was killed by the time limit (no
result file).

Once the result is durably on disk, the worker reaps its own process tree and
exits via ``os._exit`` without running interpreter-shutdown finalizers — the
same reason as the POSIX fork worker (loky teardown can hang on recent joblib
versions).

The two-argument form (no ready path) is the standalone contract: it runs the
same phases but writes no ready file.
"""
import contextlib
import os
import subprocess
import sys

from tabmini.analysis.scorer import (
    _read_payload,
    _run_fold,
    _worker_prep_phase,
    _write_result,
)


def _self_reap() -> None:
    """Kill this worker's process tree and exit, skipping interpreter shutdown.

    The fold's result is already on disk; only the fold's process tree needs
    to go away. On Windows the worker kills its own tree with
    ``taskkill /F /T`` — the worker is alive there by definition, which is
    exactly the precondition taskkill needs; the parent's kill-on-close job
    object is the backstop that covers everything the self-kill misses. On
    POSIX — where this entry point is only reached when invoked manually,
    since the scorer forks workers instead — the process simply exits and
    its own children (if any) notice the closed queue pipe and exit on
    their own.
    """
    if os.name != "posix":
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(os.getpid())],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=30,
            )
    os._exit(0)


def main(argv):
    if len(argv) not in (3, 4):
        print("usage: python -m tabmini.analysis._fold_runner <payload.pkl> "
              "<result.pkl> [<ready.pkl>]", file=sys.stderr)
        return 2
    payload_path, result_path = argv[1], argv[2]
    ready_path = argv[3] if len(argv) == 4 else None
    # cloudpickle: the payload may carry a custom estimator defined in the
    # calling script's __main__, which plain pickle cannot reconstruct in
    # this fresh interpreter. A read failure is reported through the result
    # file (like a preparation failure) so the parent gets a reason instead
    # of "worker exited without reporting".
    args = _read_payload(payload_path)
    if args is None:
        _write_result(result_path, {
            "error": (f"cannot read payload {payload_path}: the payload "
                      f"file is missing or unreadable (estimator not "
                      f"transferable?)"),
        })
        print(f"cannot read payload {payload_path}", file=sys.stderr)
        return 1
    # Phase 1: preparation (model load + device placement), budgeted by the
    # parent separately from training. A preparation failure is reported
    # through the result file and the worker exits.
    if _worker_prep_phase(args["estimator"], result_path):
        if ready_path is not None:
            _write_result(ready_path, {"ready": True})
        # Phase 2: training.
        payload = _run_fold(
            args["estimator"], args["X_tr"], args["y_tr"],
            args["X_te"], args["y_te"], args["scoring"],
            args["collect_best_params"],
        )
        _write_result(result_path, payload)
    _self_reap()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
