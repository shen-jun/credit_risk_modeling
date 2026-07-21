"""
File: src/basel/basel_engine.py

This is Phase 9 (Basel Credit Risk Analytics), the module I consider the
heart of this whole project. I implement the Basel II/III Internal
Ratings-Based (IRB) Asymptotic Single Risk Factor (ASRF) capital formula
for retail exposures exactly as specified in the Basel framework, then
build every downstream regulatory metric (Expected Loss, Unexpected
Loss, RWA, CET1/Tier1/Total capital requirements, the Standardized
Approach comparison, and the provision shortfall/surplus test) on top of
it. Every formula is re-derived step by step in docs/math_and_logic.tex;
this file is the direct code implementation of that math.

I loop over the portfolio one loan at a time in `calculate_portfolio_metrics`
rather than computing everything as one vectorized numpy expression,
because I want the per-loan capital calculation to read exactly like the
formula in the Basel text: for THIS loan, with THIS pd/lgd/ead, here is
its correlation, here is its capital requirement K, here is its RWA.

I use my own norm_cdf/norm_ppf implementation from
src/utils/stat_functions.py (built on math.erf plus Acklam's rational
approximation) instead of scipy.stats.norm, so this module - the most
important one in the project - has no dependency on a compiled external
statistics library.
"""

import math
import numpy as np
import pandas as pd

from config import config
from src.utils.stat_functions import norm_cdf, norm_ppf


class BaselEngine:
    """
    I implement the regulatory formulas as static/instance methods on this
    class, then expose one high-level method, `calculate_portfolio_metrics`,
    that a caller uses to turn arrays of PD/LGD/EAD into a full Basel risk
    report for a portfolio of loans.
    """

    def __init__(self, confidence_level=config.BASEL_CONFIDENCE_LEVEL):
        self.confidence_level = confidence_level
        # G(0.999): the inverse standard normal CDF at the regulatory
        # confidence level. I compute this once since it is the same for
        # every loan in the portfolio.
        self.z_confidence = norm_ppf(self.confidence_level)

    # ------------------------------------------------------------------
    # 1. Asset correlation (Basel "Other Retail" formula)
    # ------------------------------------------------------------------
    def retail_correlation(self, pd_value):
        """
        Basel retail (non-mortgage, non-revolving / "other retail") asset
        correlation formula:

            R(PD) = 0.03 * [ (1 - e^(-35*PD)) / (1 - e^(-35)) ]
                  + 0.16 * [ 1 - (1 - e^(-35*PD)) / (1 - e^(-35)) ]

        This formula interpolates the correlation between 3% (for very
        high-PD, high-turnover retail borrowers) and 16% (for very
        low-PD, more systematically-correlated retail borrowers) using an
        exponential weighting function of PD.
        """
        weight = (1 - math.exp(-35 * pd_value)) / (1 - math.exp(-35))
        correlation = 0.03 * weight + 0.16 * (1 - weight)
        return correlation

    # ------------------------------------------------------------------
    # 2. Capital requirement K (per unit of exposure)
    # ------------------------------------------------------------------
    def capital_requirement_k(self, pd_value, lgd_value, correlation):
        """
        Basel ASRF capital requirement formula for retail exposures
        (no maturity adjustment applies to retail under Basel):

            K = LGD * N( sqrt(1/(1-R)) * G(PD) + sqrt(R/(1-R)) * G(0.999) )
                - PD * LGD

        where N(.) is the standard normal CDF and G(.) is its inverse.
        The first term is the 99.9% confidence "worst case" conditional
        expected loss; subtracting PD*LGD (the already-provisioned
        expected loss) converts this into the UNEXPECTED loss capital
        requirement per unit of exposure.
        """
        if pd_value <= 0:
            return 0.0

        g_pd = norm_ppf(pd_value)
        systematic_term = math.sqrt(correlation / (1 - correlation)) * self.z_confidence
        idiosyncratic_term = math.sqrt(1 / (1 - correlation)) * g_pd

        worst_case_default_rate = norm_cdf(idiosyncratic_term + systematic_term)

        k = lgd_value * worst_case_default_rate - pd_value * lgd_value
        if k < 0:
            k = 0.0
        return k

    # ------------------------------------------------------------------
    # 3. Expected Loss / Unexpected Loss / RWA for a single exposure
    # ------------------------------------------------------------------
    def expected_loss(self, pd_value, lgd_value, ead_value):
        """
        EL = PD * LGD * EAD

        This is the textbook definition of Expected Loss: the average
        loss a lender should anticipate on this exposure over the
        modeling horizon, before any 99.9% confidence stress is applied.
        """
        return pd_value * lgd_value * ead_value

    def unexpected_loss(self, k_value, ead_value):
        """
        UL = K * EAD

        Unexpected Loss is the unit capital requirement K scaled up to
        dollar terms by the exposure amount. This is the loss beyond the
        expected loss that regulatory capital is meant to absorb.
        """
        return k_value * ead_value

    def risk_weighted_assets(self, k_value, ead_value):
        """
        RWA = K * 12.5 * EAD

        The factor 12.5 is exactly 1 / 8%, converting the unit capital
        requirement K into a Risk-Weighted Asset amount consistent with
        the Basel minimum Total Capital Ratio of 8%.
        """
        return k_value * 12.5 * ead_value

    # ------------------------------------------------------------------
    # 4. Standardized Approach comparison
    # ------------------------------------------------------------------
    def standardized_rwa(self, ead_value, risk_weight=config.STANDARDIZED_RETAIL_RISK_WEIGHT):
        """
        Under the Basel Standardized Approach, "regulatory retail"
        exposures receive a flat 75% risk weight (no internal PD/LGD
        model is used):

            RWA_standardized = risk_weight * EAD
        """
        return risk_weight * ead_value

    # ------------------------------------------------------------------
    # 5. Portfolio-level aggregation
    # ------------------------------------------------------------------
    def calculate_portfolio_metrics(self, pd_array, lgd_array, ead_array):
        """
        I loop over the portfolio one loan at a time. For each loan I:
          1. compute its retail asset correlation from its own PD,
          2. compute its unit capital requirement K,
          3. compute its Expected Loss, Unexpected Loss, IRB RWA, and
             Standardized RWA,
        and I accumulate portfolio-level totals as I go. I return both
        the per-loan detail table and the portfolio totals dictionary.
        """
        n_loans = len(pd_array)

        per_loan_correlation = []
        per_loan_k = []
        per_loan_el = []
        per_loan_ul = []
        per_loan_irb_rwa = []
        per_loan_std_rwa = []

        total_ead = 0.0
        total_el = 0.0
        total_ul = 0.0
        total_irb_rwa = 0.0
        total_std_rwa = 0.0

        for i in range(n_loans):
            pd_i = pd_array[i]
            lgd_i = lgd_array[i]
            ead_i = ead_array[i]

            correlation_i = self.retail_correlation(pd_i)
            k_i = self.capital_requirement_k(pd_i, lgd_i, correlation_i)

            el_i = self.expected_loss(pd_i, lgd_i, ead_i)
            ul_i = self.unexpected_loss(k_i, ead_i)
            irb_rwa_i = self.risk_weighted_assets(k_i, ead_i)
            std_rwa_i = self.standardized_rwa(ead_i)

            per_loan_correlation.append(correlation_i)
            per_loan_k.append(k_i)
            per_loan_el.append(el_i)
            per_loan_ul.append(ul_i)
            per_loan_irb_rwa.append(irb_rwa_i)
            per_loan_std_rwa.append(std_rwa_i)

            total_ead += ead_i
            total_el += el_i
            total_ul += ul_i
            total_irb_rwa += irb_rwa_i
            total_std_rwa += std_rwa_i

        per_loan_detail = pd.DataFrame({
            "pd": pd_array,
            "lgd": lgd_array,
            "ead": ead_array,
            "correlation": per_loan_correlation,
            "capital_requirement_k": per_loan_k,
            "expected_loss": per_loan_el,
            "unexpected_loss": per_loan_ul,
            "irb_rwa": per_loan_irb_rwa,
            "standardized_rwa": per_loan_std_rwa,
        })

        portfolio_totals = {
            "total_exposure": total_ead,
            "total_expected_loss": total_el,
            "total_unexpected_loss": total_ul,
            "total_irb_rwa": total_irb_rwa,
            "total_standardized_rwa": total_std_rwa,
            "irb_vs_standardized_rwa_ratio": (total_irb_rwa / total_std_rwa) if total_std_rwa > 0 else np.nan,
        }

        return per_loan_detail, portfolio_totals

    # ------------------------------------------------------------------
    # 6. Regulatory capital requirements from RWA
    # ------------------------------------------------------------------
    def capital_requirements_from_rwa(self, total_rwa):
        """
        I apply the three Basel III minimum capital ratios to the
        portfolio's total RWA to get the dollar capital a bank must hold
        against this portfolio under each capital tier, plus the capital
        conservation buffer add-on.
        """
        return {
            "cet1_requirement": total_rwa * config.CET1_MIN_RATIO,
            "tier1_requirement": total_rwa * config.TIER1_MIN_RATIO,
            "total_capital_requirement": total_rwa * config.TOTAL_CAPITAL_MIN_RATIO,
            "capital_conservation_buffer": total_rwa * config.CAPITAL_CONSERVATION_BUFFER,
            "total_requirement_with_buffer": total_rwa * (config.TOTAL_CAPITAL_MIN_RATIO + config.CAPITAL_CONSERVATION_BUFFER),
        }

    # ------------------------------------------------------------------
    # 7. Provision shortfall / surplus (IRB EL vs. accounting provisions)
    # ------------------------------------------------------------------
    def provision_shortfall_or_surplus(self, total_expected_loss, total_eligible_provisions):
        """
        Under the Basel IRB provisioning rules, a bank compares its total
        regulatory Expected Loss against its total eligible credit-loss
        provisions:

          - If EL > Provisions: the shortfall is DEDUCTED from CET1
            capital (the bank has not provisioned enough for its expected
            losses).
          - If Provisions > EL: the surplus may be added back to Tier 2
            capital, subject to a regulatory cap of 0.6% of credit-risk
            RWA (I surface the raw surplus here; the 0.6% cap is applied
            by the caller since it needs the RWA figure).
        """
        difference = total_expected_loss - total_eligible_provisions
        if difference > 0:
            return {"status": "shortfall", "amount": difference, "cet1_deduction": difference}
        else:
            return {"status": "surplus", "amount": abs(difference), "tier2_addback": abs(difference)}
