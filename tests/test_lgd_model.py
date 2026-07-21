"""
File: tests/test_lgd_model.py

I test LGDModel's fitting/prediction behavior and, separately, the
static `compute_observed_lgd` helper against a hand-computed example.
"""

import numpy as np
import pandas as pd
import pytest

from src.models.lgd_model import LGDModel


def test_compute_observed_lgd_hand_calculation():
    exposure = [10000.0, 5000.0, 0.0, 8000.0]
    recoveries = [4000.0, 5000.0, 0.0, 9000.0]  # last one: recoveries > exposure (edge case)

    observed = LGDModel.compute_observed_lgd(exposure, recoveries)

    # Loan 1: recovery rate = 4000/10000 = 0.40 -> LGD = 0.60
    assert abs(observed[0] - 0.60) < 1e-9
    # Loan 2: recovery rate = 5000/5000 = 1.00 -> LGD = 0.00
    assert abs(observed[1] - 0.00) < 1e-9
    # Loan 3: zero exposure -> I define LGD as 0.0 for this edge case
    assert abs(observed[2] - 0.00) < 1e-9
    # Loan 4: recovery rate would exceed 1.0, so I cap it at 1.0 -> LGD = 0.00
    assert abs(observed[3] - 0.00) < 1e-9


@pytest.fixture
def synthetic_lgd_dataset():
    rng = np.random.RandomState(7)
    n = 300
    dti = rng.uniform(5, 40, size=n)
    # Higher DTI -> weaker recovery capacity -> higher LGD, plus noise.
    lgd_target = np.clip(0.2 + 0.01 * dti + rng.normal(0, 0.05, size=n), 0.0, 1.0)
    X = pd.DataFrame({"dti": dti})
    return X, lgd_target


def test_lgd_model_predictions_are_bounded_in_zero_one(synthetic_lgd_dataset):
    X, y = synthetic_lgd_dataset
    model = LGDModel(feature_names=["dti"], model_type="linear_regression")
    model.fit(X, y)

    predictions = model.predict(X)
    assert (predictions >= 0.0).all()
    assert (predictions <= 1.0).all()
    assert model.training_metadata["train_mae"] < 0.15
