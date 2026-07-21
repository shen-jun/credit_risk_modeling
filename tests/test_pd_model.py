"""
File: tests/test_pd_model.py

I fit a PDModel on a small synthetic dataset that has an obvious,
strong linear relationship between one feature and the default outcome,
and check that: (1) it fits without error, (2) it returns a probability
in [0, 1] for every row, and (3) it actually recovers the known
direction of the relationship (higher risk score feature -> higher
predicted PD).
"""

import numpy as np
import pandas as pd
import pytest

from src.models.pd_model import PDModel


@pytest.fixture
def synthetic_pd_dataset():
    rng = np.random.RandomState(42)
    n = 600

    # A single feature that is strongly, monotonically related to
    # default risk, plus one pure-noise feature.
    risk_score = rng.uniform(-3, 3, size=n)
    noise_feature = rng.normal(0, 1, size=n)

    logit = 1.5 * risk_score
    prob_default = 1 / (1 + np.exp(-logit))
    default_flag = rng.binomial(1, prob_default)

    X = pd.DataFrame({"risk_score": risk_score, "noise_feature": noise_feature})
    y = default_flag
    return X, y


def test_pd_model_fits_and_predicts_valid_probabilities(synthetic_pd_dataset):
    X, y = synthetic_pd_dataset
    model = PDModel(feature_names=["risk_score", "noise_feature"], model_type="logistic_regression")
    model.fit(X, y)

    predictions = model.predict(X)
    assert len(predictions) == len(X)
    assert (predictions >= 0).all()
    assert (predictions <= 1).all()
    assert model.training_metadata["train_auc"] > 0.75


def test_pd_model_recovers_known_direction_of_relationship(synthetic_pd_dataset):
    X, y = synthetic_pd_dataset
    model = PDModel(feature_names=["risk_score", "noise_feature"], model_type="logistic_regression")
    model.fit(X, y)

    low_risk_row = pd.DataFrame({"risk_score": [-3.0], "noise_feature": [0.0]})
    high_risk_row = pd.DataFrame({"risk_score": [3.0], "noise_feature": [0.0]})

    low_pd = model.predict(low_risk_row)[0]
    high_pd = model.predict(high_risk_row)[0]

    assert high_pd > low_pd


def test_pd_model_raises_before_fit():
    model = PDModel(feature_names=["risk_score"], model_type="logistic_regression")
    with pytest.raises(RuntimeError):
        model.predict(pd.DataFrame({"risk_score": [0.0]}))


def test_pd_model_raises_on_missing_feature_column(synthetic_pd_dataset):
    X, y = synthetic_pd_dataset
    model = PDModel(feature_names=["risk_score", "a_feature_that_does_not_exist"], model_type="logistic_regression")
    with pytest.raises(ValueError):
        model.fit(X, y)


def test_pd_model_rejects_unknown_model_type():
    with pytest.raises(ValueError):
        PDModel(feature_names=["risk_score"], model_type="not_a_real_model")
