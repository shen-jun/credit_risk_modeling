"""
File: tests/test_basel_engine.py

This is, in my view, the single most important test file in this
project, since it verifies the mathematical accuracy of the Basel
regulatory capital calculations against hand-computed reference values.
I compute the expected numbers independently in each test (not by
calling the engine's own sub-methods to check the engine's own
sub-methods, which would not actually test anything) using the raw
formulas from docs/math_and_logic.tex.
"""

import math
import numpy as np
import pytest

from src.basel.basel_engine import BaselEngine
from src.utils.stat_functions import norm_cdf, norm_ppf


@pytest.fixture
def engine():
    return BaselEngine()


def test_norm_ppf_matches_known_reference_values():
    # These are well-known reference quantiles of the standard normal
    # distribution I can check against any statistics textbook or table.
    assert abs(norm_ppf(0.5) - 0.0) < 1e-8
    assert abs(norm_ppf(0.975) - 1.959963985) < 1e-6
    assert abs(norm_ppf(0.999) - 3.090232306) < 1e-6


def test_norm_cdf_is_inverse_of_norm_ppf():
    for p in [0.001, 0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 0.999]:
        x = norm_ppf(p)
        recovered_p = norm_cdf(x)
        assert abs(recovered_p - p) < 1e-8


def test_retail_correlation_bounds(engine):
    # By construction the Basel retail correlation formula must always
    # stay within [0.03, 0.16], since it is a convex combination of
    # exactly those two endpoints.
    for pd_value in [0.0001, 0.001, 0.01, 0.05, 0.10, 0.30, 0.99]:
        r = engine.retail_correlation(pd_value)
        assert 0.03 - 1e-9 <= r <= 0.16 + 1e-9

    # As PD -> 0, correlation should approach the upper bound (0.16);
    # as PD -> 1, correlation should approach the lower bound (0.03).
    assert engine.retail_correlation(0.0001) > engine.retail_correlation(0.5)


def test_capital_requirement_k_hand_calculation(engine):
    # I hand-compute K for PD=0.05, LGD=0.45 using the raw ASRF formula:
    #   R = retail correlation at PD=0.05
    #   K = LGD * N( sqrt(1/(1-R))*G(PD) + sqrt(R/(1-R))*G(0.999) ) - PD*LGD
    pd_value = 0.05
    lgd_value = 0.45

    weight = (1 - math.exp(-35 * pd_value)) / (1 - math.exp(-35))
    expected_r = 0.03 * weight + 0.16 * (1 - weight)

    g_pd = norm_ppf(pd_value)
    z_999 = norm_ppf(0.999)
    inner = math.sqrt(1 / (1 - expected_r)) * g_pd + math.sqrt(expected_r / (1 - expected_r)) * z_999
    expected_k = lgd_value * norm_cdf(inner) - pd_value * lgd_value

    computed_r = engine.retail_correlation(pd_value)
    computed_k = engine.capital_requirement_k(pd_value, lgd_value, computed_r)

    assert abs(computed_r - expected_r) < 1e-9
    assert abs(computed_k - expected_k) < 1e-9

    # K must always be strictly positive here since PD > 0 and the
    # 99.9% conditional default rate always exceeds the unconditional PD.
    assert computed_k > 0


def test_expected_loss_formula(engine):
    pd_value, lgd_value, ead_value = 0.03, 0.40, 25000.0
    expected = pd_value * lgd_value * ead_value
    assert abs(engine.expected_loss(pd_value, lgd_value, ead_value) - expected) < 1e-9


def test_rwa_equals_k_times_12_5_times_ead(engine):
    pd_value, lgd_value, ead_value = 0.04, 0.45, 15000.0
    r = engine.retail_correlation(pd_value)
    k = engine.capital_requirement_k(pd_value, lgd_value, r)

    expected_rwa = k * 12.5 * ead_value
    computed_rwa = engine.risk_weighted_assets(k, ead_value)
    assert abs(computed_rwa - expected_rwa) < 1e-6

    # And I check the identity RWA / EAD / K == exactly 12.5 (the
    # regulatory factor that is the reciprocal of the 8% minimum ratio).
    assert abs((computed_rwa / ead_value / k) - 12.5) < 1e-9


def test_standardized_rwa_uses_flat_75_percent_weight(engine):
    ead_value = 40000.0
    expected = 0.75 * ead_value
    assert abs(engine.standardized_rwa(ead_value) - expected) < 1e-9


def test_portfolio_metrics_totals_equal_sum_of_per_loan_values(engine, small_portfolio):
    pd_array, lgd_array, ead_array = small_portfolio
    detail, totals = engine.calculate_portfolio_metrics(pd_array, lgd_array, ead_array)

    assert abs(detail["expected_loss"].sum() - totals["total_expected_loss"]) < 1e-6
    assert abs(detail["irb_rwa"].sum() - totals["total_irb_rwa"]) < 1e-6
    assert abs(detail["ead"].sum() - totals["total_exposure"]) < 1e-6

    # Higher-PD loans in this portfolio must carry a higher per-dollar
    # capital requirement K (monotonicity check against the LGD=0.45
    # constant-LGD portfolio).
    k_values = detail["capital_requirement_k"].values
    assert k_values[0] < k_values[1] < k_values[2] < k_values[3] < k_values[4]


def test_capital_requirements_from_rwa_ratios(engine):
    total_rwa = 1_000_000.0
    capital = engine.capital_requirements_from_rwa(total_rwa)

    assert abs(capital["cet1_requirement"] - 45000.0) < 1e-6
    assert abs(capital["tier1_requirement"] - 60000.0) < 1e-6
    assert abs(capital["total_capital_requirement"] - 80000.0) < 1e-6
    # Tier 1 must always be >= CET1, and Total Capital must always be
    # >= Tier 1, by construction of the Basel capital hierarchy.
    assert capital["tier1_requirement"] >= capital["cet1_requirement"]
    assert capital["total_capital_requirement"] >= capital["tier1_requirement"]


def test_provision_shortfall_and_surplus_logic(engine):
    shortfall_result = engine.provision_shortfall_or_surplus(total_expected_loss=500.0, total_eligible_provisions=300.0)
    assert shortfall_result["status"] == "shortfall"
    assert abs(shortfall_result["amount"] - 200.0) < 1e-9

    surplus_result = engine.provision_shortfall_or_surplus(total_expected_loss=300.0, total_eligible_provisions=500.0)
    assert surplus_result["status"] == "surplus"
    assert abs(surplus_result["amount"] - 200.0) < 1e-9
