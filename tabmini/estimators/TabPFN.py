from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from tabpfn_client import TabPFNClassifier, init
from tabpfn_client.constants import ModelVersion

# The hosted model this benchmark pins. Leaving model_path at the server
# default would let the benchmark silently re-target whenever the provider
# changes the default; pin explicitly. Overridable via kwargs["model_path"].
_TABPFN_DEFAULT_MODEL = ModelVersion.V4


class TabPFN(ClassifierMixin, BaseEstimator):
    """A scikit-learn compatible estimator backed by the hosted TabPFN API
    (``tabpfn-client``). There is no local model: ``fit``/``predict`` run on
    the provider's servers, so ``path``/``device`` are accepted for registry
    uniformity but unused. A TabPFN API token is required: set the
    ``TABPFN_TOKEN`` environment variable (or call
    ``tabpfn_client.set_access_token``) before use.
    """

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
        # None (default): do not set n_estimators — the hosted client/server
        # default applies. A value is only forwarded when explicitly given
        # (via the constructor or kwargs).
        self.n_ensemble_configurations = n_ensemble_configurations
        self.device = device
        self.seed = seed
        self.kwargs = kwargs

    def _model_version(self):
        """The hosted model this estimator targets (default ``V4``)."""
        return self.kwargs.get("model_path", _TABPFN_DEFAULT_MODEL)

    def prepare(self, load_model=None, place_on_device=None) -> None:
        """Model-preparation stage: the client's authenticated preflight
        (``tabpfn_client.init()``) — validates the ``TABPFN_TOKEN`` against
        the server and checks reachability; no data upload, no quota.

        Run once per method in the parent process before any CV fold starts
        (the scorer's protocol), so an unusable token or unreachable API is
        charged once, not per fold. Idempotent on success (memoized per
        instance via ``self._prepared``; ``init`` is also process-memoized
        by the client — fold workers are fresh processes, so each
        re-authenticates once on its first ``fit``: one cheap round-trip,
        no data). A failure is NOT memoized, so a later retry re-checks.

        The two-phase-protocol kwargs ``load_model`` / ``place_on_device``
        are accepted for signature uniformity with the other checkpoint
        wrappers and ignored here: there is no local model to load or place.

        Raises
        ------
        RuntimeError
            On a missing token (message names ``TABPFN_TOKEN``) or any API
            failure. The scorer turns this into a NaN score with a ``prep``
            diagnostics row.
        """
        if getattr(self, "_prepared", False):
            return
        try:
            init()
        except Exception as e:
            raise RuntimeError(f"TabPFN preflight failed: {e}") from e
        self._prepared = True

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

        # Preparation stage (see prepare()): in a fresh process (e.g. a fold
        # worker) this runs the preflight once; a failure fails this fold.
        self.prepare()

        # The client is built here (not in __init__) so that sklearn's
        # cloning conventions hold: set_params()/GridSearchCV candidate values
        # change self.kwargs and are applied to the client that actually gets
        # fit. kwargs_per_classifier entries take precedence over the
        # defaults. model_path is consumed as the model version, not forwarded
        # as a constructor override.
        overrides = {"random_state": self.seed}
        if self.n_ensemble_configurations is not None:
            overrides["n_estimators"] = self.n_ensemble_configurations
        overrides.update({k: v for k, v in self.kwargs.items()
                          if k != "model_path"})
        self.predictor = TabPFNClassifier.create_default_for_version(
            self._model_version(), **overrides
        )
        self.predictor = self.predictor.fit(X, y)
        self.is_fitted_ = True

        # specify that this is a binary classifier
        self.classes_ = np.asarray([0, 1])
        self.n_classes_ = 2

        return self

    def predict(self, X) -> np.ndarray:
        """ A reference implementation of a predicting function.

        Parameters
        ----------
        X : {array-like, sparse matrix}, shape (n_samples, n_features)
            The training input samples.

        Returns
        -------
        y : ndarray, shape (n_samples,)
            The predicted class for each sample.
        """
        check_is_fitted(self)
        X = check_array(X, accept_sparse=True)

        return np.asarray(self.predictor.predict(X))

    def predict_proba(self, X) -> np.ndarray:
        """ A reference implementation of a predicting function.

        Parameters
        ----------
        X : {array-like, sparse matrix}, shape (n_samples, n_features)
            The training input samples.

        Returns
        -------
        proba : ndarray, shape (n_samples, 2)
            The raw class probabilities (no per-batch rescaling, which would
            make the output depend on the batch and distort log-loss-style
            scores).
        """
        check_is_fitted(self)
        X = check_array(X, accept_sparse=True)

        # Normalize the client's output (an ndarray or, depending on client
        # version, a DataFrame) to a 2-column array: column 1 is the
        # positive-class probability.
        proba = np.asarray(self.predictor.predict_proba(X), dtype=float)
        probability_positive_class = proba[:, 1]

        # Create a 2D array with probabilities of both classes
        return np.vstack([1 - probability_positive_class, probability_positive_class]).T

    def decision_function(self, X):
        # Get the probabilities from predict_proba
        proba = self.predict_proba(X)

        # Calculate the log of ratios for binary classification
        # Add a small constant to both the numerator and the denominator
        decision = np.log((proba[:, 1] + 1e-10) / (proba[:, 0] + 1e-10))

        return decision
