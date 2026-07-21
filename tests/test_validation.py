"""
File: tests/test_validation.py

I test the hand-rolled statistics in ModelValidator (KS, PSI, Gini,
calibration) against cases where I know the correct answer analytically,
rather than only checking that the code runs without error.
"""

import numpy as np
import pandas as pd

from src.validation.model_validation import ModelValidator


def test_gini_equals_2_auc_minus_1():
    validator = ModelValidator()

    rng = np.random.RandomState(1)
    y_true = rng.binomial(1, 0.3, size=500)
    y_score = rng.uniform(0, 1, size=500) + y_true * 0.4  # weakly informative score

    auc = validator.compute_auc(y_true, y_score)
    gini = validator.compute_gini(y_true, y_score)
    assert abs(gini - (2 * auc - 1)) < 1e-9


def test_ks_statistic_is_zero_for_uninformative_score():
    validator = ModelValidator()
    rng = np.random.RandomState(2)
    n = 2000
    y_true = rng.binomial(1, 0.2, size=n)
    # A score drawn completely independently of the label carries no
    # separating power, so the KS statistic should be close to 0.
    y_score = rng.uniform(0, 1, size=n)

    ks = validator.compute_ks_statistic(y_true, y_score)
    assert ks < 0.10


def test_ks_statistic_is_near_one_for_perfectly_separating_score():
    validator = ModelValidator()
    y_true = np.array([0] * 100 + [1] * 100)
    # Perfect separation: all goods score below all bads.
    y_score = np.array(list(range(100)) + list(range(200, 300)))

    ks = validator.compute_ks_statistic(y_true, y_score)
    assert ks > 0.99


def test_psi_is_zero_when_distributions_are_identical():
    validator = ModelValidator()
    rng = np.random.RandomState(3)
    values = rng.normal(0, 1, size=1000)

    psi, _ = validator.compute_psi(values, values, n_bins=10)
    assert abs(psi) < 1e-9


def test_psi_is_large_when_distribution_shifts_substantially():
    validator = ModelValidator()
    rng = np.random.RandomState(4)
    expected_values = rng.normal(0, 1, size=2000)
    actual_values = rng.normal(3, 1, size=2000)  # large mean shift

    psi, _ = validator.compute_psi(expected_values, actual_values, n_bins=10)
    assert psi > 0.25  # comfortably above the "significant shift" rule-of-thumb threshold


def test_calibration_table_flags_miscalibration():
    validator = ModelValidator()
    n = 1000
    rng = np.random.RandomState(5)

    # I deliberately build a badly miscalibrated model: predicted PD is
    # always 0.50 regardless of the true (much lower) 5% observed default
    # rate, so every decile's calibration_gap should be large and
    # positive (over-predicting risk).
    y_true = rng.binomial(1, 0.05, size=n)
    predicted_pd = np.full(n, 0.50)

    table = validator.compute_calibration_table(y_true, predicted_pd, n_bins=5)
    assert (table["calibration_gap"] > 0.3).all()
