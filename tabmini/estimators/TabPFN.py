from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from tabpfn import TabPFNClassifier

from tabmini.estimators._checkpoint import download_checkpoint, verify_checkpoint

# The TabPFN 0.1.11 wheel loads exactly this checkpoint (model_string='', i=0,
# e=42 in load_model_workflow) from base_path/models_diff/. It is published at
# a pinned git tag, so the URL is stable.
_TABPFN_CHECKPOINT_NAME = "prior_diff_real_checkpoint_n_0_epoch_42.cpkt"
_TABPFN_CHECKPOINT_URL = (
    "https://github.com/PriorLabs/TabPFN/raw/refs/tags/v1.0.0/tabpfn/models_diff/"
    + _TABPFN_CHECKPOINT_NAME
)
# sha256 of the pinned-tag checkpoint (103,350,223 bytes), verified against
# the downloaded file: a corrupt cache entry or a dead/moved download source
# is then detected (and recovered from) instead of being loaded.
_TABPFN_CHECKPOINT_SHA256 = (
    "3c9aadaeddbf51462af8c0ee4b3ca3c697890f77e92318abbb0821b75261c392"
)


class TabPFN(BaseEstimator, ClassifierMixin):
    """A scikit-learn compatible estimator that uses TabPFN to fit and predict data."""
    def __init__(
            self,
            path: Path,
            time_limit: int = 3600,
            n_ensemble_configurations: int = 32,
            device: str = "cpu",
            seed: int = 0,
            kwargs: dict = {}
    ):
        self.path = path
        self.time_limit = time_limit
        self.n_ensemble_configurations = n_ensemble_configurations
        self.device = device
        self.seed = seed
        self.kwargs = kwargs

    def checkpoint_path(self) -> Path:
        """Path of the TabPFN checkpoint file inside ``self.path``.

        The TabPFN 0.1.11 library looks for exactly this file under
        ``base_path/models_diff/`` and, if it is missing, downloads it itself
        *without an HTTP status check* — a dead URL would then be saved as the
        "model". Preparing the file here makes the library's download branch
        unreachable.
        """
        return Path(self.path) / "models_diff" / _TABPFN_CHECKPOINT_NAME

    def prepare(self, load_model=None, place_on_device=None) -> Path:
        """Model-preparation stage: ensure the checkpoint file is on disk
        and trusted.

        Runs once per method, in the parent process, *before* any CV fold
        starts, so the ~100 MB download is not charged against a fold's time
        budget.

        The checkpoint is trusted only when its sha256 matches the pinned-tag
        file (``_TABPFN_CHECKPOINT_SHA256``): a matching existing file is
        reused (no network I/O, and the hash is computed at most once per
        process); a corrupt cache entry — or a missing file — triggers
        exactly one controlled re-download from the 0.1.11 pinned-tag URL
        whose bytes are verified before they replace anything.

        The two-phase-protocol kwargs ``load_model`` / ``place_on_device``
        are accepted for signature uniformity with the other checkpoint
        wrappers and ignored here: TabPFN has no wrapper-side model load to
        stage (the library loads its — comparatively small — checkpoint
        itself during fit).

        Returns
        -------
        Path
            The checkpoint file's path.

        Raises
        ------
        RuntimeError
            On network failure, a non-200 status, an empty or truncated
            response, a sha256 mismatch, or a non-writable destination
            directory. A failed re-download never replaces the previous
            file.
        """
        expected = self.checkpoint_path()
        if verify_checkpoint(expected, _TABPFN_CHECKPOINT_SHA256):
            return expected
        return download_checkpoint(_TABPFN_CHECKPOINT_URL, expected,
                                   expected_sha256=_TABPFN_CHECKPOINT_SHA256)

    def fit(self, X, y) -> 'TabPFN':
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

        # Model-preparation stage: guarantee a *trusted* checkpoint exists
        # before constructing the predictor. The scorer calls prepare() once
        # per method in the parent before the fold loop; this call covers
        # standalone usage and makes fit() self-sufficient. With a matching
        # cache file this is a no-op (memoized hash check, no network I/O);
        # a corrupt cache entry is recovered by one controlled re-download.
        self.prepare(load_model=True, place_on_device=True)

        # The underlying model is built here (not in __init__) so that sklearn's
        # cloning conventions hold: set_params()/GridSearchCV candidate values
        # change self.kwargs and are applied to the model that actually gets fit.
        # kwargs_per_classifier entries take precedence over the baseline defaults.
        tabpfn_params = {
            "base_path": self.path,
            "N_ensemble_configurations": self.n_ensemble_configurations,
            "subsample_features": True,
            "device": self.device,
            "seed": self.seed,
        }
        tabpfn_params.update(self.kwargs)
        self.predictor = TabPFNClassifier(**tabpfn_params)
        self.predictor = self.predictor.fit(X, y)
        self.is_fitted_ = True

        # specify that this is a binary classifier
        self.classes_ = np.asarray([0, 1])
        self.n_classes_ = 2

        return self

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

        # Get the probability of the positive class. Return it raw: per-batch
        # rescaling (e.g. min-max) would make the output depend on the batch and
        # distort log-loss-style scores.
        probability_positive_class = self.predictor.predict_proba(X)[:, 1]

        # Create a 2D array with probabilities of both classes
        return np.vstack([1 - probability_positive_class, probability_positive_class]).T

    def predict(self, X) -> np.ndarray:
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

        # (we know this is a numpy array, because of nograd)
        return self.predictor.predict(X)  # type: ignore

    def decision_function(self, X):
        # Get the probabilities from predict_proba
        proba = self.predict_proba(X)

        # Calculate the log of ratios for binary classification
        # Add a small constant to both the numerator and the denominator
        decision = np.log((proba[:, 1] + 1e-10) / (proba[:, 0] + 1e-10))

        return decision
