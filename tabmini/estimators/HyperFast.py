from pathlib import Path

import os

import numpy as np
from hyperfast import HyperFastClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted

from tabmini.estimators._checkpoint import (
    download_checkpoint,
    load_torch_checkpoint,
    shared_aware_load_state_dict,
    verify_checkpoint,
)

# The HyperFast 1.1.1 library loads the checkpoint with torch.load(custom_path),
# so custom_path must be a *file*, not a directory. The only published source
# of the file is figshare (the library's own default).
_HYPERFAST_CHECKPOINT_NAME = "hyperfast.ckpt"
_HYPERFAST_CHECKPOINT_URL = "https://figshare.com/ndownloader/files/43484094"
# sha256 of the official 5,094,131,890-byte figshare checkpoint, verified
# against the downloaded file: a corrupt cache entry or a dead/moved download
# source is then detected (and recovered from) instead of being loaded.
_HYPERFAST_CHECKPOINT_SHA256 = (
    "a972580b96a00e11954f604f4544f2c6d46dbfdc98462c213c93ec332b4334ed"
)


class HyperFast(ClassifierMixin, BaseEstimator):
    """A scikit-learn compatible estimator that uses HyperFast to fit and predict data."""
    def __init__(
            self,
            path: Path,
            time_limit: int = 3600,
            n_ensemble_configurations: int | None = None,
            device: str = "cpu",
            seed: int = 0,
            kwargs: dict = {}
    ):
        self.path = path
        self.time_limit = time_limit
        self.feature_names = []
        # None (default): do not set n_ensemble — the library's own default
        # ensemble size applies. A value is only forwarded when explicitly
        # given (via the constructor or kwargs).
        self.n_ensemble_configurations = n_ensemble_configurations
        self.device = device
        self.seed = seed
        self.kwargs = kwargs

    def checkpoint_path(self) -> Path:
        """Path of the HyperFast checkpoint *file* inside ``self.path``."""
        return Path(self.path) / _HYPERFAST_CHECKPOINT_NAME

    def prepare(self, load_model=None, place_on_device=None) -> Path:
        """Model-preparation stage: ensure the checkpoint file is on disk and
        trusted, and (when requested) the model is loaded and placed.

        Runs once per method, in the parent process, *before* any CV fold
        starts, so neither the download nor the model load is charged
        against a fold's time budget.

        The checkpoint is trusted only when its sha256 matches the known
        official file (``_HYPERFAST_CHECKPOINT_SHA256``): an existing file
        that matches is reused (no network I/O, and the hash is computed at
        most once per process); a corrupt cache entry — or a missing file —
        triggers exactly one controlled re-download whose bytes are verified
        before they replace anything. If a user already ran the raw library
        and left the official file in the working directory, it is reused
        (again subject to the hash check) instead of downloading a second
        copy.

        Parameters
        ----------
        load_model : bool or None
            Whether to load the checkpoint into the library's model cache.
            ``None`` (default) follows the platform: on POSIX the calling
            process keeps a *CPU* copy (forked workers inherit it via
            copy-on-write); on other platforms the caller keeps only the
            checkpoint file, and each fresh worker loads its own copy in its
            own preparation phase. The scorer's parent calls with the
            default; fold workers and standalone ``fit()`` pass ``True``
            explicitly.
        place_on_device : bool or None
            Whether to move the cached model onto ``self.device``.
            ``None`` (default) places it only when ``self.device !=
            "cpu"``. The scorer's parent passes ``False``: placing the model
            would initialize CUDA in the parent process, and a later fork of
            it (a fold worker) would be a fork-after-CUDA. Placement happens
            in the worker's preparation phase instead — post-fork on POSIX
            (where it moves only that worker's copy-on-write copy), or in
            the fresh non-POSIX worker.

        Returns
        -------
        Path
            The checkpoint file's path (the expected location, or an existing
            file at the library's own default location in the current
            working directory).

        Raises
        ------
        RuntimeError
            On network failure, a non-200 status, an empty or truncated
            response, a sha256 mismatch, or a non-writable destination
            directory. A failed re-download never replaces the previous
            file.
        """
        expected = self.checkpoint_path()
        if verify_checkpoint(expected, _HYPERFAST_CHECKPOINT_SHA256):
            checkpoint = expected
        else:
            # The library's own default model_path is "hyperfast.ckpt"
            # relative to the working directory. If a user already ran the
            # raw library and left the file there, reuse it instead of
            # downloading a second copy.
            legacy = Path.cwd() / _HYPERFAST_CHECKPOINT_NAME
            if verify_checkpoint(legacy, _HYPERFAST_CHECKPOINT_SHA256):
                checkpoint = legacy
            else:
                checkpoint = download_checkpoint(
                    _HYPERFAST_CHECKPOINT_URL, expected,
                    expected_sha256=_HYPERFAST_CHECKPOINT_SHA256)
        if load_model is None:
            load_model = os.name == "posix"
        if load_model:
            # CPU-only: the prewarm never touches the device (see
            # ``place_on_device`` below).
            self._prewarm_library_model(checkpoint)
        if place_on_device is None:
            place_on_device = self.device != "cpu"
        if place_on_device and self.device != "cpu":
            # Explicit placement step, performed by the caller that owns the
            # model for training (a fold worker, or a standalone fit()) —
            # never by the scorer's parent. In a fork worker this moves only
            # this process's copy-on-write copy, so the parent (and its
            # future forks) keep holding the CPU model.
            model = HyperFastClassifier._model_cache.get(
                (str(checkpoint), self.device))
            if model is not None:
                model.to(self.device)
        return checkpoint

    def _prewarm_library_model(self, checkpoint: Path) -> None:
        """Pre-load the checkpoint into the library's model cache (CPU-only).

        The pinned torch (2.13.0) deduplicates shared-module parameters in
        ``named_parameters``, so the library's
        own strict ``load_state_dict`` rejects the official figshare
        checkpoint's duplicated shared entries (25 stored keys vs 19
        deduplicated model keys) and constructing ``HyperFastClassifier``
        would fail. This loads the same values through
        ``load_torch_checkpoint`` + ``shared_aware_load_state_dict`` (streaming,
        duplicate-verified) and stores the model under the exact key the
        library's ``_initialize_model`` checks, so the classifier reuses it
        and never runs the broken native load.

        The load is CPU-only on purpose: the cached model is placed on the
        training device by the explicit ``place_on_device`` step at the end
        of ``prepare()``, which the scorer's parent never triggers — keeping
        CUDA out of the parent is what makes forking fold workers from it
        safe. For the same reason (fork safety) the tensor setup runs under
        a 1-thread torch cap, so the parent's OpenMP pool never grows and a
        later forked fold worker of any framework cannot deadlock on a pool
        whose threads died with the fork (see the inline note).

        Idempotent: a cache hit is a no-op, so the scorer's prepare() call
        and each fold's fit() do not reload the model.
        """
        cache_key = (str(checkpoint), self.device)
        if cache_key in HyperFastClassifier._model_cache:
            return
        from types import SimpleNamespace

        from hyperfast.config import config as _hf_config
        from hyperfast.model import HyperFast as _HyperFastModel
        try:
            import torch
        except ImportError:
            # Torch-less (stubbed) environments: the model and checkpoint
            # loaders are stand-ins that run no torch parallel regions, so
            # there is no OpenMP pool to keep un-grown (see below).
            torch = None

        cfg = SimpleNamespace(**_hf_config)
        cfg.device = self.device
        cfg.torch_pca = self.kwargs.get("torch_pca", True)
        cfg.nn_bias = self.kwargs.get("nn_bias", False)
        # Fork-safety (round 5): this stage runs in the scorer's *parent*
        # process, which later forks fold workers. The tensor setup below
        # (model construction, checkpoint copies) runs OpenMP parallel
        # regions; letting them spawn libgomp worker threads here would
        # poison every later fork — the child inherits a pool whose threads
        # no longer exist, and the first parallel region in it (e.g. an
        # xgboost fold; torch and xgboost share the same libgomp instance
        # in the pinned stack) deadlocks until the per-fold deadline.
        # Capping at 1 thread keeps the parent's pool at one (the main)
        # thread; the cap is restored afterwards (the parent does no
        # further parallel work, so the pool never grows), and each forked
        # child grows its own pool on demand. The stage's cost is the
        # checkpoint stream, not these reductions. The cap is a no-op when
        # torch is absent (stubbed flow): there is then no pool to grow.
        prev_threads = torch.get_num_threads() if torch is not None else None
        if torch is not None:
            torch.set_num_threads(1)
        try:
            model = _HyperFastModel(cfg)
            state_dict = load_torch_checkpoint(checkpoint)
            shared_aware_load_state_dict(model, state_dict)
            model.eval()
        finally:
            if prev_threads is not None:
                torch.set_num_threads(prev_threads)
        HyperFastClassifier._model_cache[cache_key] = model

    def fit(self, X, y) -> 'HyperFast':
        """

        Parameters
        ----------
        X : {array-like, sparse matrix}, shape (n_samples, n_features)
            The training input samples.
        y : array-like, shape (n_samples,) or (n_samples, n_outputs)
            The target values (class labels in classification, real numbers in
            regression).

        Returns
        -------
        self : object
            Returns self.
        """
        X, y = check_X_y(X, y, accept_sparse=True)

        # Model-preparation stage: guarantee a *trusted* checkpoint file
        # exists before constructing the predictor. prepare() is idempotent —
        # a matching cached file is a no-op (memoized hash check, no network
        # I/O) and a corrupt cache entry is recovered by one controlled
        # re-download. The scorer calls prepare() once per method in the
        # parent before the fold loop (with place_on_device=False, so the
        # parent never initializes CUDA); this call covers standalone usage
        # and makes fit() self-sufficient: it loads (when the process does
        # not hold the model yet) and places it on the training device.
        checkpoint = self.prepare(load_model=True, place_on_device=True)

        # The underlying model is built here (not in __init__) so that sklearn's
        # cloning conventions hold: set_params()/GridSearchCV candidate values
        # change self.kwargs and are applied to the model that actually gets fit.
        # kwargs_per_classifier entries take precedence over the baseline defaults.
        hyperfast_params = {
            # The library loads this with torch.load, so it must be the
            # checkpoint *file*, not the model directory.
            "custom_path": str(checkpoint),
            "device": self.device,
            "optimization": None,
            # Forward the wrapper's seed; otherwise the library would silently
            # fall back to its own default (3) and runs would not be
            # reproducible across the benchmark.
            "seed": self.seed,
        }
        if self.n_ensemble_configurations is not None:
            hyperfast_params["n_ensemble"] = self.n_ensemble_configurations
        hyperfast_params.update(self.kwargs)
        self.predictor = HyperFastClassifier(**hyperfast_params)
        self.predictor = self.predictor.fit(X, y)
        self.is_fitted_ = True

        # specify that this is a binary classifier
        self.classes_ = np.asarray([0, 1])
        self.n_classes_ = 2

        return self

    # NOTE: Predict function has to come first in this file - otherwise, when trying to calculate a score,
    # SKLearn will assume this is a regressor instead of a classifier.

    def predict(self, X) -> np.ndarray:
        """ A reference implementation of a predicting function.

        Parameters
        ----------
        X : {array-like, sparse matrix}, shape (n_samples, n_features)
            The training input samples.

        Returns
        -------
        y : ndarray, shape (n_samples,)
            The predicted class labels.
        """
        check_is_fitted(self)
        X = check_array(X, accept_sparse=True)

        return np.argmax(self.predictor.predict_proba(X), axis=1)

    def predict_proba(self, X) -> np.ndarray:
        """ A reference implementation of a predicting function.

        Parameters
        ----------
        X : {array-like, sparse matrix}, shape (n_samples, n_features)
            The training input samples.

        Returns
        -------
        y : ndarray, shape (n_samples,)
            Returns an array of ones.
        """
        check_is_fitted(self)
        X = check_array(X, accept_sparse=True)

        # Return the model's raw probabilities. Per-batch rescaling (e.g. min-max)
        # would make the output depend on the batch and distort log-loss-style scores.
        probability_positive_class = self.predictor.predict_proba(X)[:, 1]

        # Create a 2D array with probabilities of both classes
        return np.vstack([1 - probability_positive_class, probability_positive_class]).T

    def decision_function(self, X):
        # Get the probabilities from predict_proba
        proba = self.predict_proba(X)

        # Calculate the log of ratios for binary classification
        decision = np.log((proba[:, 1] + 1e-10) / (proba[:, 0] + 1e-10))

        return decision
