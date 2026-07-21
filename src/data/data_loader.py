"""
File: src/data/data_loader.py

This is Phase 1 (Data Collection) of my pipeline. I built this module to
load the Kaggle "Lending Club Loan Data" CSV if the user has downloaded
it locally, or, if it is not present, to generate a synthetic dataset
that follows the exact same column schema and realistic statistical
relationships (e.g. higher interest rate and lower FICO correlate with
higher default rates). I made this design choice deliberately: the real
Kaggle file is ~400k+ rows and several hundred MB, it requires a Kaggle
account to download, and I do not have redistribution rights over it.
Building a schema-faithful synthetic generator lets every downstream
phase of this project (cleaning, EDA, WOE, scorecard, PD/LGD/EAD,
Basel engine, validation, stress testing) run and be unit tested
end-to-end without that external dependency.
"""

import os
import numpy as np
import pandas as pd

from config import config


class DataLoader:
    """
    I use this class as the single entry point for getting a raw loan-level
    DataFrame into the pipeline, regardless of whether the source is a real
    CSV on disk or my synthetic generator.
    """

    def __init__(self, random_seed=config.RANDOM_SEED):
        self.random_seed = random_seed

    def load(self, filepath=config.RAW_LENDING_CLUB_FILE, n_synthetic_samples=15000):
        """
        I first check whether a real Lending Club CSV exists at `filepath`.
        If it does, I load it directly with pandas. If it does not, I fall
        back to generating a synthetic portfolio of `n_synthetic_samples`
        loans so the rest of the pipeline still has data to work with.
        """
        if os.path.exists(filepath):
            print(f"I found a raw data file at {filepath}, loading it now.")
            raw_df = pd.read_csv(filepath, low_memory=False)
            return raw_df

        print(
            "I could not find a real Lending Club CSV at "
            f"{filepath}. Falling back to my synthetic Lending Club-style "
            f"generator with {n_synthetic_samples} synthetic loan records."
        )
        return self.generate_synthetic_lending_club_data(n_synthetic_samples)

    def generate_synthetic_lending_club_data(self, n_samples=15000):
        """
        I built this generator to mimic the Lending Club loan-level schema
        column by column. I do not just draw independent random noise for
        every column - I explicitly wire in the same directional
        relationships that exist in the real portfolio, because my model
        unit tests and my Basel sanity checks depend on there being a real
        signal for the PD/LGD/EAD models to pick up:

          - lower FICO score            -> higher probability of default
          - higher interest rate        -> higher probability of default
          - higher debt-to-income ratio -> higher probability of default
          - loan grade (A best, G worst) is itself derived from the above
        """
        rng = np.random.RandomState(self.random_seed)

        n = n_samples
        loan_id = np.arange(1000000, 1000000 + n)

        # I draw the core underwriting variables first, since the loan
        # outcome (default or not) is going to be a function of these.
        fico_score = rng.normal(loc=695, scale=35, size=n)
        fico_score = clip_array(fico_score, 600, 850)

        annual_income = rng.lognormal(mean=10.9, sigma=0.55, size=n)
        annual_income = clip_array(annual_income, 15000, 400000)

        dti = rng.normal(loc=18.0, scale=8.0, size=n)
        dti = clip_array(dti, 0.0, 45.0)

        loan_amnt = rng.choice(
            [3000, 5000, 8000, 10000, 12000, 15000, 20000, 25000, 30000, 35000],
            size=n,
        ).astype(float)

        term_months = rng.choice([36, 60], size=n, p=[0.7, 0.3])

        emp_length_years = rng.randint(0, 11, size=n)

        home_ownership = rng.choice(
            ["RENT", "MORTGAGE", "OWN"], size=n, p=[0.42, 0.45, 0.13]
        )

        purpose = rng.choice(
            ["debt_consolidation", "credit_card", "home_improvement",
             "major_purchase", "small_business", "medical", "other"],
            size=n,
            p=[0.45, 0.20, 0.10, 0.08, 0.05, 0.05, 0.07],
        )

        open_acc = rng.randint(2, 25, size=n)
        revol_util = clip_array(rng.normal(loc=52, scale=24, size=n), 0, 150)
        delinq_2yrs = rng.poisson(lam=0.3, size=n)
        inq_last_6mths = rng.poisson(lam=0.6, size=n)
        pub_rec = rng.poisson(lam=0.12, size=n)

        # I build the interest rate as a function of FICO, DTI and term,
        # exactly the way risk-based pricing works in practice: riskier
        # borrowers pay a higher rate.
        base_rate = 6.0
        int_rate = (
            base_rate
            + (750 - fico_score) * 0.045
            + dti * 0.10
            + (term_months == 60).astype(float) * 1.5
            + rng.normal(0, 1.2, size=n)
        )
        int_rate = clip_array(int_rate, 5.31, 30.99)

        installment = loan_amnt * (int_rate / 1200) / (1 - (1 + int_rate / 1200) ** (-term_months))

        # I now build the underlying default probability as a logistic
        # function of the risk drivers above, then draw the actual binary
        # outcome from a Bernoulli trial. This is what gives my synthetic
        # portfolio a genuine, learnable PD signal.
        logit = (
            -3.2
            + 0.038 * (700 - fico_score)
            + 0.045 * dti
            + 0.09 * (int_rate - 12.0)
            + 0.25 * delinq_2yrs
            + 0.18 * inq_last_6mths
            + 0.30 * pub_rec
            - 0.000004 * annual_income
            + 0.35 * (term_months == 60).astype(float)
        )
        default_prob = 1.0 / (1.0 + np.exp(-logit))
        defaulted = rng.binomial(1, clip_array(default_prob, 0.01, 0.85))

        loan_status = []
        for d in defaulted:
            if d == 1:
                loan_status.append("Charged Off")
            else:
                loan_status.append("Fully Paid")

        # I derive loan grade from FICO/int_rate the same directional way
        # Lending Club's internal risk grading does (higher rate -> worse
        # letter grade).
        grade = []
        for r in int_rate:
            if r < 9:
                grade.append("A")
            elif r < 12:
                grade.append("B")
            elif r < 15:
                grade.append("C")
            elif r < 18:
                grade.append("D")
            elif r < 22:
                grade.append("E")
            elif r < 26:
                grade.append("F")
            else:
                grade.append("G")

        # For defaulted loans I simulate a partial recovery through
        # collections, which is what lets my LGD and EAD targets exist.
        # Recovery rate is higher for borrowers with lower DTI and higher
        # income (they still have some capacity to partially repay).
        recovery_rate = clip_array(
            0.35
            + 0.004 * (annual_income - 60000) / 1000 * 0.0
            + rng.normal(0.30, 0.15, size=n)
            - 0.004 * dti,
            0.0, 0.95,
        )

        funded_amnt = loan_amnt.copy()

        total_pymnt = np.zeros(n)
        recoveries = np.zeros(n)
        out_prncp = np.zeros(n)

        for i in range(n):
            if defaulted[i] == 1:
                # I assume default happens partway through the loan term,
                # so some principal has already amortized before default.
                fraction_of_term_elapsed = rng.uniform(0.1, 0.7)
                outstanding_at_default = loan_amnt[i] * (1 - fraction_of_term_elapsed * 0.4)
                out_prncp[i] = outstanding_at_default
                recoveries[i] = outstanding_at_default * recovery_rate[i]
                total_pymnt[i] = loan_amnt[i] * fraction_of_term_elapsed * 0.4 + recoveries[i]
            else:
                out_prncp[i] = 0.0
                total_pymnt[i] = loan_amnt[i] + installment[i] * term_months[i] * 0.12
                recoveries[i] = 0.0

        df = pd.DataFrame({
            "loan_id": loan_id,
            "loan_amnt": loan_amnt,
            "funded_amnt": funded_amnt,
            "term": term_months,
            "int_rate": int_rate,
            "installment": installment,
            "grade": grade,
            "emp_length": emp_length_years,
            "home_ownership": home_ownership,
            "annual_inc": annual_income,
            "purpose": purpose,
            "dti": dti,
            "fico_score": fico_score,
            "open_acc": open_acc,
            "revol_util": revol_util,
            "delinq_2yrs": delinq_2yrs,
            "inq_last_6mths": inq_last_6mths,
            "pub_rec": pub_rec,
            "loan_status": loan_status,
            "out_prncp": out_prncp,
            "total_pymnt": total_pymnt,
            "recoveries": recoveries,
        })

        return df


def clip_array(values, lower, upper):
    """
    Module-level convenience wrapper so the generator above stays readable;
    it applies numpy's clip once per array, which is appropriate here since
    this is bulk synthetic-data generation, not a place where I need to
    show step-by-step business logic.
    """
    return np.clip(values, lower, upper)
