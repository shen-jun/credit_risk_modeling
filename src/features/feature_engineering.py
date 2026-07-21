"""
File: src/features/feature_engineering.py

This module covers the rest of Phase 4 (Feature Engineering) that sits
around the WOE binning step: deriving new candidate features from the
cleaned data, running every candidate feature through WOEBinning to get
its Information Value, selecting the subset of features whose IV clears
my minimum bar, checking pairwise correlation among the WOE-transformed
features, and splitting into train/test sets.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import config
from src.features.woe_binning import WOEBinning


class FeatureEngineer:
    """
    I orchestrate feature derivation and WOE-based feature selection here.
    I keep a dictionary of fitted WOEBinning objects (one per feature) so
    that I can apply the exact same transformation to any new data later
    (e.g. an out-of-time validation sample).
    """

    NUMERIC_CANDIDATE_FEATURES = [
        "loan_amnt", "int_rate", "installment", "annual_inc", "dti",
        "fico_score", "open_acc", "revol_util", "delinq_2yrs",
        "inq_last_6mths", "pub_rec", "emp_length",
    ]
    CATEGORICAL_CANDIDATE_FEATURES = ["home_ownership", "purpose", "grade", "term"]

    def __init__(self):
        self.woe_transformers = {}
        self.iv_summary = None
        self.selected_features = []

    def create_derived_features(self, df):
        """
        I add a handful of engineered ratios on top of the raw cleaned
        columns. Each of these is a well-known credit risk driver in its
        own right, computed explicitly row by row so the business logic
        of each ratio is visible.
        """
        df = df.copy()

        installment_to_income = []
        loan_to_income = []
        credit_lines_per_year_employed = []

        for i in range(len(df)):
            row = df.iloc[i]

            monthly_income = row["annual_inc"] / 12.0
            if monthly_income > 0:
                installment_to_income.append(row["installment"] / monthly_income)
            else:
                installment_to_income.append(0.0)

            if row["annual_inc"] > 0:
                loan_to_income.append(row["loan_amnt"] / row["annual_inc"])
            else:
                loan_to_income.append(0.0)

            years_employed = max(row["emp_length"], 1)
            credit_lines_per_year_employed.append(row["open_acc"] / years_employed)

        df["installment_to_income"] = installment_to_income
        df["loan_to_income"] = loan_to_income
        df["credit_lines_per_year_employed"] = credit_lines_per_year_employed

        return df

    def fit_woe_and_select_features(self, df, target_column="default_flag"):
        """
        I fit a WOEBinning transformer for every numeric and categorical
        candidate feature, record its Information Value, and keep only the
        features whose IV is at least the "weak predictor" threshold
        defined in config. I explicitly exclude any feature with a
        suspiciously high IV (> 0.5) since that is the classic symptom of
        a leaked variable that I missed in the cleaning step.
        """
        target_values = df[target_column].values

        numeric_features = [f for f in self.NUMERIC_CANDIDATE_FEATURES if f in df.columns]
        numeric_features += ["installment_to_income", "loan_to_income", "credit_lines_per_year_employed"]
        categorical_features = [f for f in self.CATEGORICAL_CANDIDATE_FEATURES if f in df.columns]

        summary_rows = []

        for feature_name in numeric_features:
            if feature_name not in df.columns:
                continue
            transformer = WOEBinning(feature_name, is_categorical=False)
            transformer.fit(df[feature_name].values, target_values)
            self.woe_transformers[feature_name] = transformer
            summary_rows.append({
                "feature": feature_name,
                "type": "numeric",
                "information_value": transformer.information_value,
                "strength": transformer.interpret_iv_strength(),
            })

        for feature_name in categorical_features:
            transformer = WOEBinning(feature_name, is_categorical=True)
            transformer.fit(df[feature_name].values, target_values)
            self.woe_transformers[feature_name] = transformer
            summary_rows.append({
                "feature": feature_name,
                "type": "categorical",
                "information_value": transformer.information_value,
                "strength": transformer.interpret_iv_strength(),
            })

        self.iv_summary = pd.DataFrame(summary_rows).sort_values(
            "information_value", ascending=False
        ).reset_index(drop=True)

        selected = []
        for _, row in self.iv_summary.iterrows():
            if row["information_value"] >= config.IV_WEAK_THRESHOLD and row["information_value"] < 0.5:
                selected.append(row["feature"])

        self.selected_features = selected
        return self.iv_summary

    def transform_to_woe(self, df):
        """
        I apply every fitted WOEBinning transformer to build a new
        DataFrame of WOE-scaled features, one column per selected feature,
        named '<feature>_woe'.
        """
        woe_df = pd.DataFrame(index=df.index)
        for feature_name in self.selected_features:
            transformer = self.woe_transformers[feature_name]
            woe_df[f"{feature_name}_woe"] = transformer.transform(df[feature_name].values)
        return woe_df

    def check_correlation(self, woe_df, correlation_threshold=0.75):
        """
        I compute the pairwise Pearson correlation matrix of the
        WOE-transformed features and flag any pair above
        `correlation_threshold`, since two highly correlated WOE features
        add multicollinearity to the logistic regression scorecard without
        adding independent predictive power.
        """
        correlation_matrix = woe_df.corr()
        flagged_pairs = []

        columns = correlation_matrix.columns.tolist()
        for i in range(len(columns)):
            for j in range(i + 1, len(columns)):
                corr_value = correlation_matrix.iloc[i, j]
                if abs(corr_value) >= correlation_threshold:
                    flagged_pairs.append((columns[i], columns[j], corr_value))

        return correlation_matrix, flagged_pairs

    def train_test_split_data(self, df, target_column="default_flag", test_size=config.TEST_SIZE):
        """
        I use a stratified split on the target so the default rate is
        preserved in both the training and test partitions - important
        here since defaults are the minority class.
        """
        train_df, test_df = train_test_split(
            df,
            test_size=test_size,
            random_state=config.RANDOM_SEED,
            stratify=df[target_column],
        )
        return train_df.reset_index(drop=True), test_df.reset_index(drop=True)
