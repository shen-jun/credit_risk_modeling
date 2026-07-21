"""
File: tests/test_ead_model.py

I check that EADModel enforces its two business rules on every
prediction: no negative exposure, and no exposure above the loan's
original funded amount when a cap is supplied.
"""

import numpy as np
import pandas as pd
import pytest

from src.models.ead_model import EADModel


@pytest.fixture
def synthetic_ead_dataset():
    rng = np.random.RandomState(11)
    n = 300
    loan_amnt = rng.uniform(2000, 30000, size=n)
    ead_target = loan_amnt * rng.uniform(0.3, 0.9, size=n)
    X = pd.DataFrame({"loan_amnt": loan_amnt})
    return X, ead_target


def test_ead_model_predictions_are_non_negative(synthetic_ead_dataset):
    X, y = synthetic_ead_dataset
    model = EADModel(feature_names=["loan_amnt"], model_type="linear_regression")
    model.fit(X, y)

    predictions = model.predict(X)
    assert (predictions >= 0).all()


def test_ead_model_predictions_respect_funded_amount_cap(synthetic_ead_dataset):
    X, y = synthetic_ead_dataset
    model = EADModel(feature_names=["loan_amnt"], model_type="linear_regression")
    model.fit(X, y)

    # I deliberately pass an artificially LOW cap (half of loan_amnt) to
    # confirm the cap is actually enforced rather than silently ignored.
    tight_cap = X["loan_amnt"].values * 0.5
    predictions = model.predict(X, loan_amount_cap=tight_cap)

    assert (predictions <= tight_cap + 1e-6).all()
