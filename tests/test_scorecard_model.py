"""
File: tests/test_scorecard_model.py

I test the PDO (points-to-double-odds) scaling math directly: I verify
that a fitted ScorecardModel's Factor and Offset satisfy the defining
property of the PDO convention - increasing the good:bad odds by
exactly a factor of 2 must increase the score by exactly PDO points,
regardless of where on the scale I start.
"""

import math
import numpy as np
import pandas as pd
import pytest

from src.scorecard.scorecard_model import ScorecardModel
from config import config


def test_factor_and_offset_hand_calculation():
    scorecard = ScorecardModel(base_score=600, base_odds=50.0, pdo=20)

    expected_factor = 20 / math.log(2)
    expected_offset = 600 - expected_factor * math.log(50.0)

    assert abs(scorecard.factor - expected_factor) < 1e-9
    assert abs(scorecard.offset - expected_offset) < 1e-9


def test_pdo_property_doubling_odds_adds_pdo_points():
    scorecard = ScorecardModel(base_score=600, base_odds=50.0, pdo=20)

    log_odds_1 = math.log(50.0)
    log_odds_2 = math.log(100.0)  # exactly double the odds

    score_1 = scorecard.offset + scorecard.factor * log_odds_1
    score_2 = scorecard.offset + scorecard.factor * log_odds_2

    assert abs((score_2 - score_1) - 20) < 1e-9


def test_score_at_base_odds_equals_base_score():
    scorecard = ScorecardModel(base_score=600, base_odds=50.0, pdo=20)
    log_odds_at_base = math.log(50.0)
    score_at_base = scorecard.offset + scorecard.factor * log_odds_at_base
    assert abs(score_at_base - 600) < 1e-6


@pytest.fixture
def fitted_scorecard():
    rng = np.random.RandomState(3)
    n = 400
    woe_feature = rng.normal(0, 1, size=n)
    # By construction, a HIGHER woe_feature value should correspond to a
    # LOWER chance of default (this mirrors how WOE is defined: positive
    # WOE means safer than average).
    prob_default = 1 / (1 + np.exp(2.0 * woe_feature))
    default_flag = rng.binomial(1, prob_default)

    woe_df = pd.DataFrame({"feature_a_woe": woe_feature})
    scorecard = ScorecardModel()
    scorecard.fit(woe_df, default_flag)
    return scorecard, woe_df


def test_higher_woe_produces_higher_score(fitted_scorecard):
    scorecard, _ = fitted_scorecard

    high_woe_row = pd.DataFrame({"feature_a_woe": [2.0]})
    low_woe_row = pd.DataFrame({"feature_a_woe": [-2.0]})

    high_score = scorecard.predict_score(high_woe_row)[0]
    low_score = scorecard.predict_score(low_woe_row)[0]

    assert high_score > low_score


def test_risk_grade_assignment_is_monotonic_with_score():
    scorecard = ScorecardModel()
    scores = [400, 520, 570, 620, 670, 720, 780]
    grades = scorecard.assign_risk_grade(scores)

    grade_rank = {g: i for i, g in enumerate(scorecard.risk_grade_labels)}
    ranks = [grade_rank[g] for g in grades]
    # Higher scores must map to higher-ranked (safer) grade letters.
    assert ranks == sorted(ranks)
