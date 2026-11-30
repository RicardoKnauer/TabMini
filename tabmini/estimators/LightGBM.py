from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils import check_X_y
from sklearn.utils.validation import check_is_fitted, check_array


class LightGBM(BaseEstimator, ClassifierMixin):
    """A scikit-learn compatible estimator that uses LightGBM to fit and predict data."""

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

    def fit(self, X, y) -> 'LightGBM':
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

        train_data = lgb.Dataset(
            X,
            label=y,
            feature_name=self.feature_names[1:],
        )

        # The underlying model is built here (not in __init__) so that sklearn's
        # cloning conventions hold: set_params()/GridSearchCV candidate values
        # change self.kwargs and are applied to the model that actually gets fit.
        #
        # kwargs_per_classifier entries take precedence over the baseline defaults.
        params = {
            "objective": "binary",
            "metric": "auc",
            "seed": self.seed,
        }
        params.update(self.kwargs)

        self.model = lgb.train(
            params,
            train_data,
            valid_sets=[train_data],
            valid_names=["train"],
        )

        self.is_fitted_ = True

        # specify that this is a binary classifier
        self.classes_ = np.asarray([0, 1])
        self.n_classes_ = 2

        return self

    def predict(self, X) -> np.ndarray:
        check_is_fitted(self)
        X = check_array(X, accept_sparse=True)

        # Booster.predict returns the positive-class probability.
        probability_positive_class = self.model.predict(X)

        # if this contains a NaN, replace it with 0.5 (consistent with predict_proba)
        probability_positive_class[np.isnan(probability_positive_class)] = 0.5

        return (probability_positive_class >= 0.5).astype(int)

    def predict_proba(self, X) -> np.ndarray:
        """
        Predict the probability of each sample belonging to each class.

        Parameters
        ----------
        X : {array-like, sparse matrix}, shape (n_samples, n_features)
            The input samples.

        Returns
        -------
        proba : array-like, shape (n_samples, n_classes)
            The predicted probability of the sample for each class in the model.
        """
        check_is_fitted(self)

        X = check_array(X, accept_sparse=True)

        # With the binary objective, Booster.predict returns the positive-class
        # probability. Return it raw: per-batch rescaling (e.g. min-max) would make
        # the output depend on the batch and distort log-loss-style scores.
        probability_positive_class = self.model.predict(X)

        # if this contains a NaN, replace it with 0.5
        probability_positive_class[np.isnan(probability_positive_class)] = 0.5

        # Create a 2D array with probabilities of both classes
        return np.vstack([1 - probability_positive_class, probability_positive_class]).T

    def decision_function(self, X):
        # Get the probabilities from predict_proba
        proba = self.predict_proba(X)

        # Calculate the log of ratios for binary classification
        decision = np.log((proba[:, 1] + 1e-10) / (proba[:, 0] + 1e-10))

        return decision
