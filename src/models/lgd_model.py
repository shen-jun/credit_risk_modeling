"""
File: src/models/lgd_model.py

This is Phase 7 (Loss Given Default Modeling). LGD is the fraction of
exposure a lender does NOT recover after a borrower defaults:

    LGD = 1 - RecoveryRate = 1 - (Recoveries / Exposure_at_Default)

I only train this model on the subset of loans that actually defaulted
(default_flag == 1), since LGD is only observable for defaulted
accounts. I implement three regressor backends behind a shared
interface, and I explicitly clip every prediction into [0, 1] with a
row-by-row loop since LGD is a fraction and a regressor is free to
predict outside that range.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import xgboost as xgb

from config import config
from src.models.base_model import BaseRiskModel
from src.utils.helpers import clip_values


class LGDModel(BaseRiskModel):
    """
    I use this class to estimate the Loss Given Default rate for a
    defaulted loan, i.e. the percentage of the exposure the lender
    ultimately loses after accounting for recoveries.
    """

    SUPPORTED_MODEL_TYPES = ["linear_regression", "random_forest", "xgboost"]

    def __init__(self, feature_names, model_type="linear_regression"):
        super().__init__(model_name=f"LGD_{model_type}", feature_names=feature_names)

        if model_type not in self.SUPPORTED_MODEL_TYPES:
            raise ValueError(f"model_type must be one of {self.SUPPORTED_MODEL_TYPES}, got '{model_type}'.")

        self.model_type = model_type
        self.estimator = self._build_estimator(model_type)

    def _build_estimator(self, model_type):
        if model_type == "linear_regression":
            return LinearRegression()
        elif model_type == "random_forest":
            return RandomForestRegressor(
                n_estimators=200, max_depth=5, min_samples_leaf=20,
                random_state=config.RANDOM_SEED, n_jobs=-1,
            )
        elif model_type == "xgboost":
            return xgb.XGBRegressor(
                n_estimators=200, max_depth=3, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8,
                random_state=config.RANDOM_SEED,
            )

    def fit(self, X, y):
        """
        `y` here is the observed LGD for each defaulted loan in the
        training set: y_i = 1 - (recoveries_i / exposure_at_default_i).
        """
        X_selected = self._select_features(X)
        self.estimator.fit(X_selected.values, y)
        self.is_fitted = True

        train_predictions = self.predict(X)
        train_mae = mean_absolute_error(y, train_predictions)
        self.training_metadata["train_mae"] = train_mae
        self.training_metadata["n_training_samples"] = len(X_selected)
        print(f"[{self.model_name}] fit complete. Training MAE = {train_mae:.4f}")
        return self

    def predict(self, X):
        """
        I predict the raw LGD rate, then clip every value into [0, 1]
        one at a time since LGD cannot be negative (that would mean the
        lender profited from a default) or exceed 100% (that would mean
        negative recoveries).
        """
        self._check_is_fitted()
        X_selected = self._select_features(X)
        raw_predictions = self.estimator.predict(X_selected.values)
        clipped_predictions = clip_values(raw_predictions, 0.0, 1.0)
        return clipped_predictions

    @staticmethod
    def compute_observed_lgd(exposure_at_default, recoveries):
        """
        I compute the historically observed LGD for a set of defaulted
        loans, looping row by row rather than doing the division as one
        vectorized numpy operation so a zero-exposure edge case is
        handled explicitly instead of silently producing a NaN/inf.
        """
        observed_lgd = []
        for exposure, recovery in zip(exposure_at_default, recoveries):
            if exposure <= 0:
                observed_lgd.append(0.0)
            else:
                recovery_rate = recovery / exposure
                if recovery_rate > 1.0:
                    recovery_rate = 1.0
                if recovery_rate < 0.0:
                    recovery_rate = 0.0
                observed_lgd.append(1.0 - recovery_rate)
        return np.array(observed_lgd)
