"""
File: tests/test_stress_test.py

I check three properties of my single-factor stress testing
implementation: (1) a zero-shock 'baseline' scenario must reproduce the
unstressed PD exactly, (2) an adverse (negative Z) shock must always
increase PD relative to baseline, and (3) more severe shocks must
produce monotonically worse outcomes (higher stressed PD, higher
Expected Loss, higher RWA).
"""

import numpy as np
import pytest

from src.stress_testing.stress_test import StressTester
from src.basel.basel_engine import BaselEngine


@pytest.fixture
def stress_tester():
    return StressTester()


def test_zero_shock_reproduces_baseline_pd_exactly(stress_tester):
    pd_base = 0.05
    correlation = stress_tester.basel_engine.retail_correlation(pd_base)
    stressed = stress_tester.stress_single_pd(pd_base, correlation, z_shock=0.0)
    assert abs(stressed - pd_base) < 1e-9


def test_negative_shock_increases_pd(stress_tester):
    pd_base = 0.03
    correlation = stress_tester.basel_engine.retail_correlation(pd_base)

    stressed_mild = stress_tester.stress_single_pd(pd_base, correlation, z_shock=-1.0)
    stressed_severe = stress_tester.stress_single_pd(pd_base, correlation, z_shock=-2.0)

    assert stressed_mild > pd_base
    assert stressed_severe > stressed_mild


def test_positive_shock_decreases_pd(stress_tester):
    pd_base = 0.03
    correlation = stress_tester.basel_engine.retail_correlation(pd_base)
    stressed = stress_tester.stress_single_pd(pd_base, correlation, z_shock=1.0)
    assert stressed < pd_base


def test_run_all_scenarios_monotonic_severity(stress_tester):
    pd_array = np.array([0.02, 0.05])
    lgd_array = np.array([0.45, 0.45])
    ead_array = np.array([10000.0, 10000.0])

    summary = stress_tester.run_all_scenarios(pd_array, lgd_array, ead_array)
    summary_indexed = summary.set_index("scenario")

    baseline_el = summary_indexed.loc["baseline", "total_expected_loss"]
    moderate_el = summary_indexed.loc["moderate_recession", "total_expected_loss"]
    severe_el = summary_indexed.loc["severe_recession", "total_expected_loss"]

    assert baseline_el < moderate_el < severe_el

    baseline_rwa = summary_indexed.loc["baseline", "total_irb_rwa"]
    severe_rwa = summary_indexed.loc["severe_recession", "total_irb_rwa"]
    assert severe_rwa > baseline_rwa


def test_lgd_multiplier_is_capped_at_one(stress_tester):
    # I construct an artificially high baseline LGD so that even the
    # mildest stress multiplier would push it above 1.0 if I forgot the
    # cap.
    detail, totals = stress_tester.run_scenario(
        pd_array=np.array([0.05]),
        lgd_array=np.array([0.98]),
        ead_array=np.array([10000.0]),
        scenario_name="severe_recession",
    )
    assert detail.loc[0, "lgd"] <= 1.0
