"""
File: tests/conftest.py

I define shared pytest fixtures here so every test module can reuse the
same small, hand-constructed sample datasets instead of each writing its
own. I intentionally keep these datasets tiny (a few dozen rows) and
fully deterministic - I want to be able to hand-check the expected
answer to a WOE/IV or Basel calculation myself before asserting it in a
test.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def tiny_raw_loan_df():
    """
    A small, hand-built raw loan DataFrame with the same column schema
    DataLoader produces, including a few intentional data-quality issues
    (a missing annual_inc, a duplicated loan_id, an int_rate stored as a
    percentage string) so DataCleaner has something real to fix.
    """
    data = {
        "loan_id": [1, 2, 3, 4, 4, 6, 7, 8],
        "loan_amnt": [10000, 15000, 5000, 20000, 20000, 8000, 12000, 30000],
        "funded_amnt": [10000, 15000, 5000, 20000, 20000, 8000, 12000, 30000],
        "term": ["36 months", "60 months", "36 months", "36 months", "36 months", "60 months", "36 months", "60 months"],
        "int_rate": ["10.5%", "15.2%", "7.9%", "22.1%", "22.1%", "9.0%", "13.4%", "28.5%"],
        "installment": [325.0, 360.0, 156.0, 770.0, 770.0, 166.0, 407.0, 950.0],
        "grade": ["B", "C", "A", "E", "E", "A", "C", "G"],
        "emp_length": [5, 2, 10, 0, 0, 7, 3, 1],
        "home_ownership": ["RENT", "MORTGAGE", "OWN", "RENT", "RENT", "MORTGAGE", "RENT", "RENT"],
        "annual_inc": [55000, 72000, np.nan, 40000, 40000, 90000, 61000, 35000],
        "purpose": ["debt_consolidation", "credit_card", "medical", "small_business",
                    "small_business", "home_improvement", "credit_card", "other"],
        "dti": [18.2, 12.4, 9.1, 30.5, 30.5, 8.0, 20.1, 35.0],
        "fico_score": [700, 720, 760, 640, 640, 780, 690, 610],
        "open_acc": [8, 10, 5, 12, 12, 6, 9, 15],
        "revol_util": [45.0, 30.0, 20.0, 80.0, 80.0, 15.0, 55.0, 95.0],
        "delinq_2yrs": [0, 0, 0, 2, 2, 0, 1, 3],
        "inq_last_6mths": [1, 0, 0, 3, 3, 0, 1, 4],
        "pub_rec": [0, 0, 0, 1, 1, 0, 0, 2],
        "loan_status": ["Fully Paid", "Fully Paid", "Fully Paid", "Charged Off",
                        "Charged Off", "Fully Paid", "Current", "Charged Off"],
        "out_prncp": [0, 0, 0, 12000, 12000, 0, 6000, 22000],
        "total_pymnt": [11200, 17500, 5400, 9500, 9500, 8900, 4000, 11000],
        "recoveries": [0, 0, 0, 4000, 4000, 0, 0, 6000],
    }
    return pd.DataFrame(data)


@pytest.fixture
def tiny_woe_bin_counts():
    """
    A hand-computable good/bad bin count table I use to check the WOE and
    IV formulas directly against a calculator, independent of the
    WOEBinning class's binning logic.
    """
    return {
        "good_counts": [180, 150, 100, 70],
        "bad_counts": [20, 30, 40, 60],
    }


@pytest.fixture
def small_portfolio():
    """
    A small hand-built portfolio of PD/LGD/EAD triples used to test the
    Basel engine. I chose round PD/LGD numbers on purpose so the
    intermediate math is easy to sanity-check by hand.
    """
    pd_array = np.array([0.01, 0.02, 0.05, 0.10, 0.20])
    lgd_array = np.array([0.45, 0.45, 0.45, 0.45, 0.45])
    ead_array = np.array([10000.0, 10000.0, 10000.0, 10000.0, 10000.0])
    return pd_array, lgd_array, ead_array
