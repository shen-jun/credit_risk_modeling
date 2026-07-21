"""
File: src/models/pd_model.py

This is Phase 6 (Probability of Default Modeling). I implement PDModel
as a subclass of BaseRiskModel that can wrap any of four underlying
algorithms - logistic regression, decision tree, random forest, or
XGBoost - behind the same fit/predict interface. I picked this design
(one class, a `model_type` switch) rather than four separate classes
because all four algorithms are solving literally the same supervised
classification problem; only the estimator construction differs, and I
did not want to duplicate the evaluation logic four times.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
import xgboost as xgb

from config import config
from src.models.base_model import BaseRiskModel


class PDModel(BaseRiskModel):
    """
    I use this class to estimate the Probability of Default: the
    likelihood that a borrower defaults within the modeling horizon
    (config.DEFAULT_HORIZON_MONTHS). `model_type` selects which
    underlying classifier I build.
    """

    SUPPORTED_MODEL_TYPES = ["logistic_regression", "decision_tree", "random_forest", "xgboost"]

    def __init__(self, feature_names, model_type="logistic_regression"):
        super().__init__(model_name=f"PD_{model_type}", feature_names=feature_names)

        if model_type not in self.SUPPORTED_MODEL_TYPES:
            raise ValueError(f"model_type must be one of {self.SUPPORTED_MODEL_TYPES}, got '{model_type}'.")

        self.model_type = model_type
        self.estimator = self._build_estimator(model_type)

    def _build_estimator(self, model_type):
        if model_type == "logistic_regression":
            return LogisticRegression(max_iter=1000, random_state=config.RANDOM_SEED)
        elif model_type == "decision_tree":
            return DecisionTreeClassifier(max_depth=5, min_samples_leaf=50, random_state=config.RANDOM_SEED)
        elif model_type == "random_forest":
            return RandomForestClassifier(
                n_estimators=200, max_depth=6, min_samples_leaf=30,
                random_state=config.RANDOM_SEED, n_jobs=-1,
            )
        elif model_type == "xgboost":
            return xgb.XGBClassifier(
                n_estimators=200, max_depth=4, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8,
                random_state=config.RANDOM_SEED, eval_metric="logloss",
            )

    def fit(self, X, y):
        X_selected = self._select_features(X)
        self.estimator.fit(X_selected.values, y)
        self.is_fitted = True

        train_predicted_pd = self.predict(X)
        train_auc = roc_auc_score(y, train_predicted_pd)
        self.training_metadata["train_auc"] = train_auc
        self.training_metadata["n_training_samples"] = len(X_selected)
        print(f"[{self.model_name}] fit complete. Training AUC = {train_auc:.4f}")
        return self

    def predict(self, X):
        """
        I return the predicted Probability of Default for every row -
        this is `predict_proba(...)[:, 1]`, the probability of the
        positive class (default_flag == 1).
        """
        self._check_is_fitted()
        X_selected = self._select_features(X)
        probabilities = self.estimator.predict_proba(X_selected.values)
        pd_estimates = probabilities[:, 1]
        return pd_estimates

    def get_feature_importance(self):
        """
        I extract feature importance in a way appropriate to the
        underlying estimator: absolute logistic regression coefficients
        for the linear model, and the built-in `feature_importances_`
        attribute for the tree-based models.
        """
        self._check_is_fitted()

        importance_values = []
        if self.model_type == "logistic_regression":
            coefficients = self.estimator.coef_[0]
            for c in coefficients:
                importance_values.append(abs(c))
        else:
            importance_values = list(self.estimator.feature_importances_)

        importance_table = pd.DataFrame({
            "feature": self.feature_names,
            "importance": importance_values,
        }).sort_values("importance", ascending=False).reset_index(drop=True)

        return importance_table
