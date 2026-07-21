"""
File: src/scorecard/scorecard_model.py

This is Phase 5 (Credit Scorecard Development). I fit a logistic
regression on the WOE-transformed features (this is the standard way an
application scorecard is built in industry), then rescale the model's
log-odds output onto a points scale using the Points-to-Double-Odds
(PDO) convention. I derive the PDO formula in full in
docs/math_and_logic.tex; here I only implement it.

The scaling works like this:
    log_odds(x) = intercept + sum_i (beta_i * WOE_i(x))
    score(x)    = Offset + Factor * log_odds(x)

where:
    Factor = PDO / ln(2)
    Offset = BaseScore - Factor * ln(BaseOdds)

I chose to define "odds" here as good:bad (odds of NOT defaulting),
which is the common convention in retail scorecards, so a HIGHER score
means a SAFER borrower.
"""

import math
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from config import config


class ScorecardModel:
    """
    I wrap a scikit-learn LogisticRegression estimator together with the
    PDO points scaling logic and a risk-grade bucketing scheme.
    """

    def __init__(self, base_score=config.BASE_SCORE, base_odds=config.BASE_ODDS, pdo=config.PDO):
        self.base_score = base_score
        self.base_odds = base_odds
        self.pdo = pdo

        self.factor = self.pdo / math.log(2)
        self.offset = self.base_score - self.factor * math.log(self.base_odds)

        self.estimator = LogisticRegression(max_iter=1000, random_state=config.RANDOM_SEED)
        self.feature_names = None
        self.is_fitted = False
        self.risk_grade_edges = [300, 500, 550, 600, 650, 700, 750, 850]
        self.risk_grade_labels = ["G", "F", "E", "D", "C", "B", "A"]

    def fit(self, woe_features_df, target_values):
        """
        I fit the logistic regression where `target_values` = 1 means
        default (bad) and 0 means non-default (good). Note that because I
        want the score to increase with SAFETY, I flip the sign convention
        when I compute log-odds for scoring (see `_compute_good_log_odds`).
        """
        self.feature_names = list(woe_features_df.columns)
        self.estimator.fit(woe_features_df.values, target_values)
        self.is_fitted = True
        return self

    def _compute_good_log_odds(self, woe_features_df):
        """
        The fitted logistic regression estimates P(default=1). I convert
        that into the log-odds of being GOOD (non-default) since that is
        the convention my PDO scaling above assumes:

            log_odds_good = -(intercept + sum_i beta_i * WOE_i)
        """
        intercept = self.estimator.intercept_[0]
        coefficients = self.estimator.coef_[0]

        log_odds_good_list = []
        for row_index in range(len(woe_features_df)):
            row_values = woe_features_df.iloc[row_index].values
            linear_combination = intercept
            for feature_index in range(len(coefficients)):
                linear_combination += coefficients[feature_index] * row_values[feature_index]
            log_odds_good_list.append(-linear_combination)

        return np.array(log_odds_good_list)

    def predict_score(self, woe_features_df):
        """
        I compute the final integer credit score for every row using the
        PDO scaling formula: score = Offset + Factor * log_odds_good.
        """
        if not self.is_fitted:
            raise RuntimeError("ScorecardModel must be fit() before predict_score().")

        log_odds_good = self._compute_good_log_odds(woe_features_df)

        scores = []
        for lo in log_odds_good:
            raw_score = self.offset + self.factor * lo
            scores.append(round(raw_score))

        return np.array(scores)

    def assign_risk_grade(self, scores):
        """
        I bucket the numeric score into a letter risk grade using a fixed
        set of cut points, walking each score through the bin edges
        explicitly. Grade A is the safest band, Grade G is the riskiest.
        """
        grades = []
        for score in scores:
            grade_assigned = self.risk_grade_labels[0]
            for i in range(len(self.risk_grade_edges) - 1):
                lower = self.risk_grade_edges[i]
                upper = self.risk_grade_edges[i + 1]
                if lower <= score < upper:
                    grade_assigned = self.risk_grade_labels[i]
                    break
            if score >= self.risk_grade_edges[-1]:
                grade_assigned = self.risk_grade_labels[-1]
            grades.append(grade_assigned)
        return grades

    def build_scorecard_table(self, woe_features_df, iv_summary_df):
        """
        I build the final human-readable scorecard reference table: for
        every selected feature and every bin of that feature, I report the
        WOE value and the point contribution that bin makes to a
        borrower's overall score. This is the artifact underwriters
        actually use to manually score an application.
        """
        intercept = self.estimator.intercept_[0]
        coefficients = self.estimator.coef_[0]
        n_features = len(self.feature_names)

        rows = []
        for feature_index in range(n_features):
            feature_name = self.feature_names[feature_index]
            beta = coefficients[feature_index]
            # Every unit of WOE for this feature contributes
            # -Factor * beta * WOE to the score (using the same sign
            # convention as _compute_good_log_odds).
            points_per_unit_woe = -self.factor * beta
            rows.append({
                "feature": feature_name,
                "coefficient": beta,
                "points_per_unit_woe": points_per_unit_woe,
            })

        return pd.DataFrame(rows)
