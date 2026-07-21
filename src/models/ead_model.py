"""
File: src/models/ead_model.py

This is Phase 8 (Exposure at Default Modeling). EAD is the total
outstanding exposure a lender is owed at the moment a borrower defaults.
For the installment loans in the Lending Club portfolio there is no
revolving undrawn commitment to worry about (unlike a credit card line),
so EAD is essentially the outstanding principal balance at the point of
default, which I already reconstruct from `out_prncp` during synthetic
data generation / data cleaning. I still fit a real model for it (rather
than just using the raw column) because in a production setting I need
to be able to PREDICT EAD for loans that have not defaulted yet, as an
input to the forward-looking Basel Expected Loss calculation.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

from config import config
from src.models.base_model import BaseRiskModel
from src.utils.helpers import clip_values


class EADModel(BaseRiskModel):
    """
    I use this class to estimate the Exposure at Default in dollar terms.
    I enforce two business rules on every prediction: EAD cannot be
    negative, and EAD cannot exceed the loan's original funded amount
    (a borrower cannot owe more principal than they were originally lent
    plus what has been paid down).
    """

    SUPPORTED_MODEL_TYPES = ["linear_regression", "random_forest", "gradient_boosting"]

    def __init__(self, feature_names, model_type="linear_regression"):
        super().__init__(model_name=f"EAD_{model_type}", feature_names=feature_names)

        if model_type not in self.SUPPORTED_MODEL_TYPES:
            raise ValueError(f"model_type must be one of {self.SUPPORTED_MODEL_TYPES}, got '{model_type}'.")

        self.model_type = model_type
        self.estimator = self._build_estimator(model_type)

    def _build_estimator(self, model_type):
        if model_type == "linear_regression":
            return LinearRegression()
        elif model_type == "random_forest":
            return RandomForestRegressor(
                n_estimators=200, max_depth=6, min_samples_leaf=20,
                random_state=config.RANDOM_SEED, n_jobs=-1,
            )
        elif model_type == "gradient_boosting":
            return GradientBoostingRegressor(
                n_estimators=200, max_depth=3, learning_rate=0.05,
                random_state=config.RANDOM_SEED,
            )

    def fit(self, X, y):
        X_selected = self._select_features(X)
        self.estimator.fit(X_selected.values, y)
        self.is_fitted = True

        train_predictions_raw = self.estimator.predict(X_selected.values)
        train_mae = mean_absolute_error(y, train_predictions_raw)
        self.training_metadata["train_mae"] = train_mae
        self.training_metadata["n_training_samples"] = len(X_selected)
        print(f"[{self.model_name}] fit complete. Training MAE = ${train_mae:,.2f}")
        return self

    def predict(self, X, loan_amount_cap=None):
        """
        I predict raw EAD, then enforce the business floor/ceiling rules
        row by row. If `loan_amount_cap` (a Series/array aligned to X) is
        supplied, I cap each prediction at that loan's original funded
        amount; otherwise I only enforce the non-negativity floor.
        """
        self._check_is_fitted()
        X_selected = self._select_features(X)
        raw_predictions = self.estimator.predict(X_selected.values)

        final_predictions = []
        for i in range(len(raw_predictions)):
            value = raw_predictions[i]
            if value < 0:
                value = 0.0
            if loan_amount_cap is not None:
                cap = loan_amount_cap[i] if not hasattr(loan_amount_cap, "iloc") else loan_amount_cap.iloc[i]
                if value > cap:
                    value = cap
            final_predictions.append(value)

        return np.array(final_predictions)
