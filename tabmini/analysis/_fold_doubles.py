"""Minimal estimators for the two-phase fold-protocol regression tests.

The non-POSIX fold worker is a *fresh* interpreter that unpickles the fold's
estimator from the payload, so any double that test must hand it has to be
importable from there — hence a package module rather than a test file. They
simulate a checkpoint-based method (an expensive, once-per-process model
"load" performed by ``prepare``) without pulling in a model framework.
"""
import os
import time

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class CachingPrepEstimator(ClassifierMixin, BaseEstimator):
    """Simulates a checkpoint-based method's preparation and training stages.

    ``prepare`` plays the model load: the first time it runs in a given
    process it sleeps ``prep_seconds`` (the "load"), marks the per-process
    cache (``_loaded_in_this_process`` — the same process-global semantics as
    a library's model cache), and, when ``load_counter`` is given, appends
    its pid to that file so a test can count how many processes performed
    the load and which. A second call in the same process (or a fork child
    that inherited the mark) is a cache hit: no sleep, no counter entry.

    With ``load_model=False`` the stage is file-only: no load, no counter
    entry — the stage a non-POSIX parent performs (the parent must not keep
    an unnecessary copy of the model; each fresh worker loads its own in its
    preparation phase).

    ``fit`` also calls ``prepare`` (as the real wrappers' ``fit()`` do for
    standalone usage), so an implementation that never runs an explicit
    preparation stage pays the "load" inside the training deadline.
    """

    _loaded_in_this_process = False

    def __init__(self, prep_seconds: float = 0.0, load_counter=None):
        self.prep_seconds = prep_seconds
        self.load_counter = load_counter

    def prepare(self, load_model=None, place_on_device=None):
        if load_model is False:
            return
        if CachingPrepEstimator._loaded_in_this_process:
            return
        if self.prep_seconds:
            time.sleep(self.prep_seconds)
        CachingPrepEstimator._loaded_in_this_process = True
        if self.load_counter:
            with open(self.load_counter, "a") as f:
                f.write(f"{os.getpid()}\n")

    def fit(self, X, y):
        self.prepare()
        self.is_fitted_ = True
        # specify that this is a binary classifier
        self.classes_ = np.asarray([0, 1])
        self.n_classes_ = 2
        return self

    def predict_proba(self, X):
        return np.tile([0.5, 0.5], (len(X), 1))


class CrashInFitEstimator(ClassifierMixin, BaseEstimator):
    """Preparation succeeds, then training dies without reporting (a worker
    crash after ``ready``)."""

    def prepare(self, load_model=None, place_on_device=None):
        return

    def fit(self, X, y):
        os._exit(4)

    def predict_proba(self, X):
        return np.tile([0.5, 0.5], (len(X), 1))
