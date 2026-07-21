"""
File: src/models/base_model.py

In this module I define the abstract base class that every risk
component model in my platform (PD, LGD, EAD) inherits from. I built
this base class so all three model families share one interface: fit,
predict, evaluate, save/load. This is what lets my Basel engine consume
PD, LGD and EAD numbers without caring which specific algorithm produced
them.
"""

from abc import ABC, abstractmethod
import pickle
import numpy as np
import pandas as pd


class BaseRiskModel(ABC):
    """
    Abstract base class for all risk component models.

    Concrete subclasses (PDModel, LGDModel, EADModel) must implement
    `fit` and `predict`. I keep all shared bookkeeping - the feature
    list, the fitted flag, the underlying estimator, training metadata -
    here so I never repeat it three times.
    """

    def __init__(self, model_name, feature_names):
        self.model_name = model_name
        self.feature_names = list(feature_names)
        self.is_fitted = False
        self.estimator = None
        self.training_metadata = {}

    @abstractmethod
    def fit(self, X, y):
        """Every subclass must implement how it fits its underlying estimator."""
        raise NotImplementedError

    @abstractmethod
    def predict(self, X):
        """Every subclass must implement how it produces its risk parameter estimate."""
        raise NotImplementedError

    def _check_is_fitted(self):
        if not self.is_fitted:
            raise RuntimeError(
                f"Model '{self.model_name}' has not been fitted yet. "
                f"I need to call .fit() before .predict()."
            )

    def _select_features(self, X):
        """
        I explicitly check that every feature I expect is present before
        slicing the DataFrame, so a silent column-name typo does not turn
        into a confusing downstream shape error.
        """
        missing_columns = []
        for column_name in self.feature_names:
            if column_name not in X.columns:
                missing_columns.append(column_name)

        if len(missing_columns) > 0:
            raise ValueError(
                f"The following features required by '{self.model_name}' "
                f"are missing from the input data: {missing_columns}"
            )
        return X[self.feature_names].copy()

    def save(self, filepath):
        with open(filepath, "wb") as f:
            pickle.dump(self, f)
        print(f"I saved model '{self.model_name}' to {filepath}.")

    @staticmethod
    def load(filepath):
        with open(filepath, "rb") as f:
            return pickle.load(f)
