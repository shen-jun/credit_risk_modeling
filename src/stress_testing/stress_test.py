"""
File: src/stress_testing/stress_test.py

This is Phase 11 (Stress Testing). I stress the portfolio's PD using a
single-factor Z-score shift built on the same asset-correlation formula
that underlies the Basel IRB capital calculation, which is what makes
this stress test methodologically consistent with the Basel engine
rather than an arbitrary ad-hoc shock.

I want to flag one modeling subtlety I ran into while building this,
because I think it matters and I do not want to hide it: the FULL Basel
worst-case-default-rate formula,

    WCDR(Z) = N( (G(PD) - sqrt(R)*Z) / sqrt(1-R) )

is the conditional default probability GIVEN a realization Z of the
systematic factor. Because N(.) is a nonlinear function, plugging in the
"average" value Z=0 does NOT return PD (Jensen's inequality) - it
returns something else. That formula is exactly right for computing the
Basel 99.9% worst-case rate (where Z is fixed at G(0.999) by regulation
and there is no "baseline" case to reproduce), but it is the wrong tool
for a scenario-comparison stress test, where I specifically need my
"baseline" scenario (Z=0, no stress) to reproduce today's reported PD
exactly, so that every other scenario can be read as a clean delta
against it.

So for THIS module I instead use a simpler, self-anchoring single-factor
shift that does not divide by sqrt(1-R):

    PD_stressed(Z) = N( G(PD_base) - sqrt(R) * Z )

At Z=0 this collapses to N(G(PD_base)) = PD_base exactly, by
construction - the identity my baseline scenario in config.STRESS_SCENARIOS
depends on. For Z < 0 (an adverse macro shock, in my sign convention)
the argument to N(.) increases, which increases the stressed PD, since
N(.) is monotonically increasing; more negative Z produces a larger
increase. I derive both formulas side by side, and explain exactly why I
picked the second one for this module, in docs/math_and_logic.tex.

On top of the stressed PD, I also apply a multiplicative LGD haircut per
scenario (recoveries are typically weaker in a downturn), and I feed
both into the BaselEngine to get the stressed EL/RWA/capital impact.
"""

import math
import numpy as np
import pandas as pd

from config import config
from src.utils.stat_functions import norm_cdf, norm_ppf
from src.utils.helpers import clip_values
from src.basel.basel_engine import BaselEngine


class StressTester:
    """
    I run each of the scenarios defined in config.STRESS_SCENARIOS against
    a baseline portfolio of PD/LGD/EAD arrays, and report the resulting
    change in Expected Loss, RWA, and regulatory capital relative to the
    baseline.
    """

    def __init__(self):
        self.basel_engine = BaselEngine()

    def stress_single_pd(self, pd_base, correlation, z_shock):
        """
        Applies my single-factor Z-score shift to one obligor's baseline
        PD, given that obligor's asset correlation with the systematic
        factor and the scenario's macro shock Z:

            PD_stressed = N( G(PD_base) - sqrt(R) * Z )

        By construction, z_shock = 0 always returns exactly pd_base (see
        the module docstring for why I chose this formula, and how it
        differs from the full Basel WCDR conditional-PD formula used
        inside BaselEngine.capital_requirement_k).
        """
        if pd_base <= 0:
            return 0.0
        if pd_base >= 1:
            return 1.0

        g_pd = norm_ppf(pd_base)
        shifted_g = g_pd - math.sqrt(correlation) * z_shock
        stressed_pd = norm_cdf(shifted_g)
        return stressed_pd

    def run_scenario(self, pd_array, lgd_array, ead_array, scenario_name):
        """
        I loop over the portfolio one loan at a time, compute that loan's
        own asset correlation (same retail formula the Basel engine
        uses), apply the scenario's systematic shock to get its stressed
        PD, and apply the scenario's LGD multiplier (capped at 1.0) to
        get its stressed LGD. EAD I hold constant, since for closed-end
        installment loans (no revolving undrawn line) there is no
        draw-down effect to model under stress.
        """
        if scenario_name not in config.STRESS_SCENARIOS:
            raise ValueError(f"Unknown stress scenario '{scenario_name}'.")

        scenario = config.STRESS_SCENARIOS[scenario_name]
        z_shock = scenario["z_shock"]
        lgd_multiplier = scenario["lgd_multiplier"]

        n_loans = len(pd_array)
        stressed_pd = []
        stressed_lgd = []

        for i in range(n_loans):
            pd_i = pd_array[i]
            lgd_i = lgd_array[i]

            correlation_i = self.basel_engine.retail_correlation(pd_i)
            pd_stressed_i = self.stress_single_pd(pd_i, correlation_i, z_shock)

            lgd_stressed_i = lgd_i * lgd_multiplier
            if lgd_stressed_i > 1.0:
                lgd_stressed_i = 1.0

            stressed_pd.append(pd_stressed_i)
            stressed_lgd.append(lgd_stressed_i)

        stressed_pd = np.array(stressed_pd)
        stressed_lgd = np.array(stressed_lgd)

        detail, totals = self.basel_engine.calculate_portfolio_metrics(
            stressed_pd, stressed_lgd, ead_array
        )
        totals["scenario_name"] = scenario_name
        totals["z_shock"] = z_shock
        totals["lgd_multiplier"] = lgd_multiplier
        totals["description"] = scenario["description"]

        return detail, totals

    def run_all_scenarios(self, pd_array, lgd_array, ead_array):
        """
        I run every scenario defined in config.STRESS_SCENARIOS (including
        the zero-shock 'baseline' scenario, which should reproduce the
        unstressed Basel metrics exactly) and return one summary table
        comparing them side by side, together with the capital impact
        (delta versus baseline) of each adverse scenario.
        """
        summary_rows = []
        baseline_totals = None

        for scenario_name in config.STRESS_SCENARIOS.keys():
            _, totals = self.run_scenario(pd_array, lgd_array, ead_array, scenario_name)

            capital_impact = self.basel_engine.capital_requirements_from_rwa(totals["total_irb_rwa"])

            row = {
                "scenario": scenario_name,
                "description": totals["description"],
                "z_shock": totals["z_shock"],
                "lgd_multiplier": totals["lgd_multiplier"],
                "total_expected_loss": totals["total_expected_loss"],
                "total_irb_rwa": totals["total_irb_rwa"],
                "cet1_requirement": capital_impact["cet1_requirement"],
                "total_capital_requirement": capital_impact["total_capital_requirement"],
            }
            summary_rows.append(row)

            if scenario_name == "baseline":
                baseline_totals = row

        summary_df = pd.DataFrame(summary_rows)

        if baseline_totals is not None:
            summary_df["el_increase_vs_baseline"] = summary_df["total_expected_loss"] - baseline_totals["total_expected_loss"]
            summary_df["rwa_increase_vs_baseline"] = summary_df["total_irb_rwa"] - baseline_totals["total_irb_rwa"]
            summary_df["capital_increase_vs_baseline"] = summary_df["total_capital_requirement"] - baseline_totals["total_capital_requirement"]

        return summary_df
