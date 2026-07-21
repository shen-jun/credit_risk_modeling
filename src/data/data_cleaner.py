"""
File: src/data/data_cleaner.py

This is Phase 2 (Data Cleaning) of my pipeline. I wrote this as a single
DataCleaner class that I call once and chain through its methods in a
fixed order: missing values, duplicates, dtypes, outliers, leakage
removal, categorical encoding. I kept every step as its own method with
an explicit for-loop over columns or rows, because I want anyone
reviewing this code to be able to see exactly which rule was applied to
which column, rather than trusting a single opaque pandas one-liner.
"""

import numpy as np
import pandas as pd

from config import config


class DataCleaner:
    """
    I run the raw loan-level DataFrame through this class before any
    feature engineering happens. Every method returns a new, cleaned
    DataFrame so I can inspect the intermediate state of the data at each
    step if something looks wrong.
    """

    def __init__(self):
        self.cleaning_log = []
        self.leakage_data = None
        self.category_mappings = {}

    def _log(self, message):
        self.cleaning_log.append(message)
        print(f"[DataCleaner] {message}")

    def handle_missing_values(self, df):
        """
        I loop over every column one at a time. For numeric columns I fill
        missing values with the column median (robust to the heavy right
        skew that income and DTI have in this kind of data). For
        categorical/text columns I fill with the string 'Unknown' rather
        than the mode, because in credit data a missing category is often
        informative in its own right (e.g. a missing employment length
        often correlates with self-employed or unemployed borrowers).
        """
        df = df.copy()
        for column_name in df.columns:
            n_missing = df[column_name].isna().sum()
            if n_missing == 0:
                continue

            if pd.api.types.is_numeric_dtype(df[column_name]):
                fill_value = df[column_name].median()
                df[column_name] = df[column_name].fillna(fill_value)
                self._log(
                    f"Filled {n_missing} missing values in numeric column "
                    f"'{column_name}' with the median value {fill_value:.2f}."
                )
            else:
                df[column_name] = df[column_name].fillna("Unknown")
                self._log(
                    f"Filled {n_missing} missing values in categorical "
                    f"column '{column_name}' with 'Unknown'."
                )
        return df

    def remove_duplicates(self, df, id_column="loan_id"):
        """
        I drop exact duplicate rows first, then drop any duplicate
        loan_id (keeping the first occurrence), since a duplicated
        primary key almost always indicates a data ingestion error rather
        than two genuinely distinct loans.
        """
        df = df.copy()
        n_before = len(df)
        df = df.drop_duplicates()
        n_after_exact = len(df)
        self._log(f"Removed {n_before - n_after_exact} exact duplicate rows.")

        if id_column in df.columns:
            df = df.drop_duplicates(subset=[id_column], keep="first")
            n_after_id = len(df)
            self._log(
                f"Removed {n_after_exact - n_after_id} rows with duplicate "
                f"'{id_column}' values."
            )
        return df

    def convert_data_types(self, df):
        """
        I explicitly coerce the columns I know should be numeric back to
        numeric (handling stray strings like a trailing '%' sign or 'months'
        suffix that show up in the raw Lending Club export for columns
        such as int_rate and term), and I explicitly coerce the loan_id
        column to a plain integer.
        """
        df = df.copy()

        if "int_rate" in df.columns and df["int_rate"].dtype == object:
            cleaned_values = []
            for raw_value in df["int_rate"]:
                if isinstance(raw_value, str):
                    cleaned_values.append(float(raw_value.replace("%", "").strip()))
                else:
                    cleaned_values.append(raw_value)
            df["int_rate"] = cleaned_values
            self._log("Converted 'int_rate' from percentage strings to floats.")

        if "term" in df.columns and df["term"].dtype == object:
            cleaned_terms = []
            for raw_value in df["term"]:
                if isinstance(raw_value, str):
                    digits_only = "".join(ch for ch in raw_value if ch.isdigit())
                    cleaned_terms.append(int(digits_only))
                else:
                    cleaned_terms.append(raw_value)
            df["term"] = cleaned_terms
            self._log("Converted 'term' from strings like '36 months' to integers.")

        if "loan_id" in df.columns:
            df["loan_id"] = df["loan_id"].astype(int)

        return df

    def handle_outliers(self, df, numeric_columns=None, iqr_multiplier=3.0):
        """
        I apply a classic Tukey IQR fence to each numeric column, but I use
        a wide multiplier of 3.0 (rather than the textbook 1.5) since
        credit variables like annual_inc and revol_util are genuinely
        heavy-tailed in real portfolios, and I do not want to over-clip
        legitimate high-income or high-utilization borrowers. I cap
        (winsorize) rather than delete outlier rows so I do not lose
        otherwise-informative default/non-default observations.
        """
        df = df.copy()
        if numeric_columns is None:
            numeric_columns = ["annual_inc", "dti", "revol_util", "loan_amnt", "int_rate"]

        for column_name in numeric_columns:
            if column_name not in df.columns:
                continue

            q1 = df[column_name].quantile(0.25)
            q3 = df[column_name].quantile(0.75)
            iqr = q3 - q1
            lower_fence = q1 - iqr_multiplier * iqr
            upper_fence = q3 + iqr_multiplier * iqr

            n_capped = 0
            capped_values = []
            for raw_value in df[column_name]:
                if raw_value < lower_fence:
                    capped_values.append(lower_fence)
                    n_capped += 1
                elif raw_value > upper_fence:
                    capped_values.append(upper_fence)
                    n_capped += 1
                else:
                    capped_values.append(raw_value)

            df[column_name] = capped_values
            if n_capped > 0:
                self._log(
                    f"Capped {n_capped} outlier values in '{column_name}' "
                    f"to the range [{lower_fence:.2f}, {upper_fence:.2f}]."
                )
        return df

    def remove_data_leakage(self, df, leakage_columns=None):
        """
        I drop every column that is only observable AFTER the loan outcome
        is already known. Training a PD model with 'recoveries' or
        'total_pymnt' still in the feature set would let the model see
        the answer before it predicts it - this is the single most common
        mistake I have seen in beginner credit scoring projects, so I
        made it an explicit, auditable step of its own rather than folding
        it silently into feature selection later.

        Before I drop these columns I stash them in `self.leakage_data`,
        indexed identically to the returned DataFrame. I do this because
        the LGD and EAD models (Phases 7-8) legitimately NEED fields like
        'recoveries' and 'out_prncp' - not as model FEATURES, but to
        construct their TARGET variable, and only for the subset of loans
        that actually defaulted. That is a fundamentally different use
        than exposing them as PD model inputs, so I keep them available
        through this side channel instead of deleting the information
        entirely.
        """
        df = df.copy()
        if leakage_columns is None:
            leakage_columns = config.LEAKAGE_COLUMNS

        columns_actually_dropped = []
        columns_present = [c for c in leakage_columns if c in df.columns]
        self.leakage_data = df[columns_present].copy()

        for column_name in columns_present:
            df = df.drop(columns=[column_name])
            columns_actually_dropped.append(column_name)

        if len(columns_actually_dropped) > 0:
            self._log(
                f"Dropped post-outcome leakage columns from the PD feature "
                f"set (retained separately for LGD/EAD target construction): "
                f"{columns_actually_dropped}."
            )
        return df

    def encode_categorical_variables(self, df, categorical_columns=None):
        """
        I build an explicit integer mapping dictionary for each categorical
        column by looping over its sorted unique values. I store the
        mapping as a new '<column>_encoded' column and keep the original
        text column too, since the WOE binning step later needs the raw
        category labels, not the integer codes.
        """
        df = df.copy()
        if categorical_columns is None:
            categorical_columns = ["home_ownership", "purpose", "grade"]

        self.category_mappings = {}
        for column_name in categorical_columns:
            if column_name not in df.columns:
                continue

            unique_values = sorted(df[column_name].dropna().unique().tolist())
            mapping = {}
            for index, category_value in enumerate(unique_values):
                mapping[category_value] = index

            encoded_values = []
            for raw_value in df[column_name]:
                encoded_values.append(mapping.get(raw_value, -1))

            df[f"{column_name}_encoded"] = encoded_values
            self.category_mappings[column_name] = mapping
            self._log(f"Encoded categorical column '{column_name}' into {len(mapping)} integer levels.")

        return df

    def build_target_variable(self, df, status_column="loan_status"):
        """
        I construct the binary PD target `default_flag` from the raw
        loan_status text field, and I drop loans whose outcome is still
        censored (e.g. loan_status == 'Current') since I do not yet know
        whether they will eventually default.
        """
        df = df.copy()

        keep_mask = []
        default_flag = []
        for status_value in df[status_column]:
            if status_value in config.BAD_LOAN_STATUSES:
                keep_mask.append(True)
                default_flag.append(1)
            elif status_value in config.GOOD_LOAN_STATUSES:
                keep_mask.append(True)
                default_flag.append(0)
            else:
                keep_mask.append(False)
                default_flag.append(np.nan)

        df["default_flag"] = default_flag
        n_before = len(df)
        df = df[pd.Series(keep_mask, index=df.index)].copy()
        df["default_flag"] = df["default_flag"].astype(int)
        n_after = len(df)
        self._log(
            f"Built binary 'default_flag' target and removed "
            f"{n_before - n_after} rows with a censored/unknown outcome."
        )
        return df

    def run_full_cleaning_pipeline(self, df):
        """
        I chain every cleaning step above in the order I consider correct
        for this problem: types first (so numeric operations below work),
        then duplicates, then the target variable, then missing values and
        outliers, then leakage removal, then categorical encoding last.
        """
        df = self.convert_data_types(df)
        df = self.remove_duplicates(df)
        df = self.build_target_variable(df)
        df = self.handle_missing_values(df)
        df = self.handle_outliers(df)
        df = self.remove_data_leakage(df)
        df = self.encode_categorical_variables(df)
        self._log(f"Final cleaned dataset shape: {df.shape}.")
        return df
