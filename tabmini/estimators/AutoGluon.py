from pathlib import Path

import numpy as np
import pandas as pd
from autogluon.tabular import TabularPredictor
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted


class AutoGluon(ClassifierMixin, BaseEstimator):
    def __init__(
            self,
            path: Path,
            time_limit: int = 3600,
            presets=None,
            seed: int = 0,
            kwargs: dict = {}
    ):

        if presets is None:
            presets = ["best_quality"]

        self.path = path
        self.feature_names = []
        self.target_name = "label"
        self.time_limit = time_limit
        self.presets = presets
        self.seed = seed
        self.kwargs = kwargs

    def fit(self, X, y) -> 'AutoGluon':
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

        # For AutoGluon we need data and target to be in the same DataFrame
        self.feature_names = [f"{i}" for i in range(X.shape[1])]

        feature_names_train = self.feature_names.copy()
        feature_names_train.insert(0, self.target_name)

        train_data = pd.DataFrame(
            np.hstack((np.array(y)[:, np.newaxis], X)),
            columns=feature_names_train
        )

        # The underlying predictor is built here (not in __init__) so that sklearn's
        # cloning conventions hold: set_params()/GridSearchCV candidate values
        # change self.kwargs and are applied to the model that actually gets fit.
        # kwargs_per_classifier entries take precedence over the baseline defaults.
        autogluon_params = {
            "label": self.target_name,
            "path": str(self.path.absolute()),
            "verbosity": 0,
            "log_to_file": True,
            "eval_metric": "roc_auc",
        }
        autogluon_params.update(self.kwargs)
        self.predictor = TabularPredictor(**autogluon_params)

        self.predictor = self.predictor.fit(train_data, presets=self.presets, time_limit=self.time_limit)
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

        eval_data = pd.DataFrame(X, columns=self.feature_names, dtype=object)

        return np.asarray(self.predictor.predict(eval_data))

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

        eval_data = pd.DataFrame(X, columns=self.feature_names, dtype=object)

        # Return the model's raw probabilities. Per-batch rescaling (e.g. min-max)
        # would make the output depend on the batch and distort log-loss-style scores.
        probability_positive_class = self.predictor.predict_proba(eval_data, as_pandas=False, as_multiclass=False)

        # Create a 2D array with probabilities of both classes
        return np.vstack([1 - probability_positive_class, probability_positive_class]).T

    def decision_function(self, X):
        # Get the probabilities from predict_proba
        proba = self.predict_proba(X)

        # Calculate the log of ratios for binary classification
        decision = np.log((proba[:, 1] + 1e-10) / (proba[:, 0] + 1e-10))

        return decision
