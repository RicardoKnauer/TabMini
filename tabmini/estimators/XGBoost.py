from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils import check_X_y
from sklearn.utils.validation import check_is_fitted, check_array
from xgboost import XGBClassifier


class XGBoost(BaseEstimator, ClassifierMixin):
    """A scikit-learn compatible estimator that uses XGBoost to fit and predict data."""

    def __init__(
            self,
            path: Path,
            time_limit: int = 3600,
            device: str = "cpu",
            seed: int = 0,
            kwargs: dict = {}
    ):
        self.path = path
        self.time_limit = time_limit
        self.device = device
        self.seed = seed
        self.kwargs = kwargs

    def fit(self, X, y) -> 'XGBoost':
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

        self.feature_names = [f"f{i}" for i in range(X.shape[1])]
        self.feature_names.insert(0, "target")

        # The underlying model is built here (not in __init__) so that sklearn's
        # cloning conventions hold: set_params()/GridSearchCV candidate values
        # change self.kwargs and are applied to the model that actually gets fit.
        #
        # kwargs_per_classifier entries take precedence over the baseline defaults.
        xgb_params = {
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "random_state": self.seed,
        }
        xgb_params.update(self.kwargs)
        self.xgb = XGBClassifier(**xgb_params)

        self.model = self.xgb.fit(X, y)

        # specify that this is a binary classifier
        self.classes_ = np.asarray([0, 1])
        self.n_classes_ = 2

        return self

    def predict(self, X) -> np.ndarray:
        check_is_fitted(self)
        X = check_array(X, accept_sparse=True)

        return self.model.predict(X)

    def predict_proba(self, X):
        check_is_fitted(self)
        X = check_array(X, accept_sparse=True)

        # Return the model's raw probabilities. Per-batch rescaling (e.g. min-max)
        # would make the output depend on the batch and distort log-loss-style scores.
        probability_positive_class = self.model.predict_proba(X)[:, 1]

        # Create a 2D array with probabilities of both classes
        return np.vstack([1 - probability_positive_class, probability_positive_class]).T

    def decision_function(self, X):
        # Get the probabilities from predict_proba
        proba = self.predict_proba(X)

        # Calculate the log of ratios for binary classification
        decision = np.log((proba[:, 1] + 1e-10) / (proba[:, 0] + 1e-10))

        return decision
