"""
File: tests/test_data_cleaner.py

I test each DataCleaner method in isolation against the small,
hand-built `tiny_raw_loan_df` fixture, where I know exactly what the
correct output should be because I constructed the input myself.
"""

import numpy as np
import pandas as pd

from src.data.data_cleaner import DataCleaner


def test_convert_data_types_strips_percent_and_months(tiny_raw_loan_df):
    cleaner = DataCleaner()
    converted = cleaner.convert_data_types(tiny_raw_loan_df)

    assert converted["int_rate"].dtype != object
    assert abs(converted.loc[0, "int_rate"] - 10.5) < 1e-9
    assert converted.loc[0, "term"] == 36
    assert converted.loc[1, "term"] == 60


def test_remove_duplicates_drops_repeated_loan_id(tiny_raw_loan_df):
    cleaner = DataCleaner()
    converted = cleaner.convert_data_types(tiny_raw_loan_df)
    deduped = cleaner.remove_duplicates(converted)

    # The raw fixture has 8 rows, two of which share loan_id == 4 and are
    # exact duplicates, so I expect exactly 7 rows to remain.
    assert len(deduped) == 7
    assert deduped["loan_id"].duplicated().sum() == 0


def test_build_target_variable_drops_censored_and_labels_correctly(tiny_raw_loan_df):
    cleaner = DataCleaner()
    converted = cleaner.convert_data_types(tiny_raw_loan_df)
    deduped = cleaner.remove_duplicates(converted)
    targeted = cleaner.build_target_variable(deduped)

    # One row has loan_status == 'Current' (censored) and should be
    # dropped entirely.
    assert "Current" not in targeted["loan_status"].values
    assert len(targeted) == 6

    charged_off_rows = targeted[targeted["loan_status"] == "Charged Off"]
    fully_paid_rows = targeted[targeted["loan_status"] == "Fully Paid"]
    assert (charged_off_rows["default_flag"] == 1).all()
    assert (fully_paid_rows["default_flag"] == 0).all()


def test_handle_missing_values_fills_numeric_with_median(tiny_raw_loan_df):
    cleaner = DataCleaner()
    converted = cleaner.convert_data_types(tiny_raw_loan_df)

    median_income = converted["annual_inc"].median()
    filled = cleaner.handle_missing_values(converted)

    assert filled["annual_inc"].isna().sum() == 0
    # Row index 2 was the one with the missing income in the fixture.
    assert abs(filled.loc[2, "annual_inc"] - median_income) < 1e-9


def test_handle_outliers_caps_extreme_values(tiny_raw_loan_df):
    cleaner = DataCleaner()
    converted = cleaner.convert_data_types(tiny_raw_loan_df)
    filled = cleaner.handle_missing_values(converted)

    q1 = filled["dti"].quantile(0.25)
    q3 = filled["dti"].quantile(0.75)
    iqr = q3 - q1
    expected_upper_fence = q3 + 3.0 * iqr

    capped = cleaner.handle_outliers(filled, numeric_columns=["dti"])
    assert capped["dti"].max() <= expected_upper_fence + 1e-9


def test_remove_data_leakage_drops_columns_but_keeps_them_aside(tiny_raw_loan_df):
    cleaner = DataCleaner()
    converted = cleaner.convert_data_types(tiny_raw_loan_df)
    cleaned_no_leak = cleaner.remove_data_leakage(converted)

    assert "recoveries" not in cleaned_no_leak.columns
    assert "out_prncp" not in cleaned_no_leak.columns
    assert "total_pymnt" not in cleaned_no_leak.columns

    # But I expect the values to still be retrievable from the side
    # channel `cleaner.leakage_data` for LGD/EAD target construction.
    assert cleaner.leakage_data is not None
    assert "recoveries" in cleaner.leakage_data.columns
    assert list(cleaner.leakage_data["recoveries"]) == list(converted["recoveries"])


def test_encode_categorical_variables_builds_consistent_integer_map(tiny_raw_loan_df):
    cleaner = DataCleaner()
    encoded = cleaner.encode_categorical_variables(tiny_raw_loan_df, categorical_columns=["home_ownership"])

    assert "home_ownership_encoded" in encoded.columns
    # Every row sharing the same category text should map to the same
    # integer code.
    rent_codes = encoded.loc[encoded["home_ownership"] == "RENT", "home_ownership_encoded"]
    assert rent_codes.nunique() == 1


def test_full_cleaning_pipeline_runs_end_to_end(tiny_raw_loan_df):
    cleaner = DataCleaner()
    result = cleaner.run_full_cleaning_pipeline(tiny_raw_loan_df)

    assert "default_flag" in result.columns
    assert result.isna().sum().sum() == 0
    assert "recoveries" not in result.columns
    assert len(cleaner.cleaning_log) > 0
