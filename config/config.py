"""
File: config/config.py

I centralize every hardcoded constant and file path used across the
platform in this single module. When I first built this project I had
these numbers scattered inside individual scripts, and every time I
changed a Basel parameter I had to hunt through the codebase to update
it in five different places. Now every other module imports its
constants from here, so I only ever have one place to change.
"""

import os

# ---------------------------------------------------------------------------
# I. FILE SYSTEM PATHS
# ---------------------------------------------------------------------------
# I resolve paths relative to the project root so the pipeline runs the
# same way regardless of the working directory it is launched from.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
PROCESSED_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
REPORTS_DIR = os.path.join(PROJECT_ROOT, "data", "reports")

# I ship this project without the actual Kaggle "Lending Club Loan Data"
# CSV because the file is several hundred MB and is distributed under
# Kaggle's own terms of use, not mine to redistribute. If the user has
# downloaded it themselves, they should place it here and point
# RAW_LENDING_CLUB_FILE at it. Otherwise my DataLoader class falls back
# to a synthetic generator that mimics the same column schema and
# realistic statistical relationships, so the rest of the pipeline
# (cleaning, WOE, scorecard, PD/LGD/EAD, Basel engine, validation,
# stress testing) runs end to end without the real file.
RAW_LENDING_CLUB_FILE = os.path.join(RAW_DATA_DIR, "lending_club_loans.csv")

# ---------------------------------------------------------------------------
# II. RANDOM SEED
# ---------------------------------------------------------------------------
# I fix this seed everywhere I touch randomness (synthetic data, train/test
# split, model initialization) so that my results are reproducible between
# runs and so my unit tests are deterministic.
RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# III. MODELING CONFIGURATION
# ---------------------------------------------------------------------------
TEST_SIZE = 0.30
DEFAULT_HORIZON_MONTHS = 12

# I define "default" for the PD target the same way Lending Club labels
# a charged-off or defaulted loan: any loan_status in this list is
# treated as the bad (event = 1) outcome. Everything else that has
# terminated is treated as good (event = 0). Loans still "Current" are
# excluded from PD model training since their outcome is not yet known.
BAD_LOAN_STATUSES = ["Charged Off", "Default", "Does not meet the credit policy. Status:Charged Off"]
GOOD_LOAN_STATUSES = ["Fully Paid", "Does not meet the credit policy. Status:Fully Paid"]
CENSORED_LOAN_STATUSES = ["Current", "In Grace Period", "Late (16-30 days)", "Late (31-120 days)", "Issued"]

# I remove these columns during the leakage-removal step of data cleaning.
# Every one of these fields is only observed AFTER the loan outcome is
# already known (post-origination collections/recovery/payment fields),
# so leaving them in the PD feature set would let the model "cheat".
LEAKAGE_COLUMNS = [
    "total_pymnt", "total_pymnt_inv", "total_rec_prncp", "total_rec_int",
    "total_rec_late_fee", "recoveries", "collection_recovery_fee",
    "last_pymnt_amnt", "last_pymnt_d", "next_pymnt_d",
    "out_prncp", "out_prncp_inv", "debt_settlement_flag",
    "settlement_status", "settlement_amount", "hardship_flag",
]

# ---------------------------------------------------------------------------
# IV. WOE / SCORECARD CONFIGURATION
# ---------------------------------------------------------------------------
N_WOE_BINS = 10
MIN_BIN_SIZE_FRACTION = 0.05      # I do not allow a WOE bin smaller than 5% of the sample.
IV_WEAK_THRESHOLD = 0.02
IV_MEDIUM_THRESHOLD = 0.10
IV_STRONG_THRESHOLD = 0.30

# Points-to-double-odds (PDO) scorecard scaling. These are the same
# conventions used across most retail scorecard shops: I anchor the
# scorecard so that a borrower at BASE_ODDS good:bad ratio scores
# BASE_SCORE points, and every PDO points of score change doubles the
# odds of being good.
BASE_SCORE = 600
BASE_ODDS = 50.0      # 50 good customers for every 1 bad customer at the base score
PDO = 20               # points to double the odds

# ---------------------------------------------------------------------------
# V. BASEL REGULATORY CONSTANTS
# ---------------------------------------------------------------------------
# Basel confidence level used in the IRB Asymptotic Single Risk Factor
# (ASRF) capital formula. 99.9% is the regulatory standard.
BASEL_CONFIDENCE_LEVEL = 0.999

# Minimum regulatory capital ratios under Basel III (as a fraction of RWA).
CET1_MIN_RATIO = 0.045
TIER1_MIN_RATIO = 0.060
TOTAL_CAPITAL_MIN_RATIO = 0.080
CAPITAL_CONSERVATION_BUFFER = 0.025

# Standardized approach risk weight I apply to retail unsecured exposures
# (Basel standardized approach assigns 75% to "regulatory retail").
STANDARDIZED_RETAIL_RISK_WEIGHT = 0.75

# ---------------------------------------------------------------------------
# VI. STRESS TESTING SCENARIOS
# ---------------------------------------------------------------------------
# Each scenario carries a systematic factor shock Z (in standard-normal
# units, negative = adverse) applied through the single-factor Vasicek
# model, plus an LGD haircut multiplier representing weaker recoveries
# in a downturn. I picked these Z values to correspond loosely to the
# severity language used in Fed/EBA stress test scenario design
# (baseline, adverse, severely adverse).
STRESS_SCENARIOS = {
    "baseline": {"z_shock": 0.0, "lgd_multiplier": 1.00, "description": "No macroeconomic stress applied."},
    "moderate_recession": {"z_shock": -1.0, "lgd_multiplier": 1.05, "description": "Mild economic downturn, unemployment rising moderately."},
    "high_unemployment": {"z_shock": -1.5, "lgd_multiplier": 1.10, "description": "Sharp rise in unemployment reduces borrower repayment capacity."},
    "severe_recession": {"z_shock": -2.0, "lgd_multiplier": 1.20, "description": "Severe GDP contraction, comparable to a 1-in-100-year downturn."},
    "interest_rate_shock": {"z_shock": -1.2, "lgd_multiplier": 1.08, "description": "Rapid rate hikes increase borrower debt service burden."},
}
