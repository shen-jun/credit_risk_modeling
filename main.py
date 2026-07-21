"""
File: main.py

This is the top-level pipeline script I run end to end for this project.
It walks through every phase of the assignment brief in order - data
collection, cleaning, feature engineering/WOE, scorecard development,
PD/LGD/EAD modeling, the Basel analytics engine, model validation, and
stress testing - printing a short summary after each phase and saving
the key artifacts (cleaned dataset, scorecard table, Basel risk report,
stress test summary) into data/processed and data/reports.

I run this with:  python main.py
"""

import os
import pandas as pd

from config import config
from src.data.data_loader import DataLoader
from src.data.data_cleaner import DataCleaner
from src.features.feature_engineering import FeatureEngineer
from src.scorecard.scorecard_model import ScorecardModel
from src.models.pd_model import PDModel
from src.models.lgd_model import LGDModel
from src.models.ead_model import EADModel
from src.basel.basel_engine import BaselEngine
from src.validation.model_validation import ModelValidator
from src.stress_testing.stress_test import StressTester


def main():
    os.makedirs(config.PROCESSED_DATA_DIR, exist_ok=True)
    os.makedirs(config.REPORTS_DIR, exist_ok=True)

    # ------------------------------------------------------------------
    # Phase 1 & 2: Data Collection and Cleaning
    # ------------------------------------------------------------------
    print("\n=== PHASE 1-2: DATA COLLECTION AND CLEANING ===")
    loader = DataLoader()
    raw_df = loader.load()

    cleaner = DataCleaner()
    clean_df = cleaner.run_full_cleaning_pipeline(raw_df)
    clean_df.to_csv(os.path.join(config.PROCESSED_DATA_DIR, "cleaned_modeling_dataset.csv"), index=False)

    # The leakage columns (recoveries, out_prncp, total_pymnt, ...) were
    # stripped out of clean_df's feature set, but DataCleaner kept them
    # aside in `cleaner.leakage_data` (same row index as clean_df) since
    # I still need them to build the LGD/EAD targets below.
    leakage_df = cleaner.leakage_data

    default_rate = clean_df["default_flag"].mean()
    print(f"Cleaned dataset: {clean_df.shape[0]} loans, {default_rate:.2%} observed default rate.")

    # ------------------------------------------------------------------
    # Phase 4: Feature Engineering / WOE / IV
    # ------------------------------------------------------------------
    print("\n=== PHASE 4: FEATURE ENGINEERING (WOE / IV) ===")
    engineer = FeatureEngineer()
    engineered_df = engineer.create_derived_features(clean_df)

    # I re-attach the leakage columns here (same row index as clean_df,
    # since none of the cleaning steps after build_target_variable() drop
    # rows) purely so they can ride along through the train/test split
    # below and be available later for LGD/EAD target construction. They
    # are NOT part of engineer.NUMERIC_CANDIDATE_FEATURES /
    # CATEGORICAL_CANDIDATE_FEATURES, so the WOE/PD feature selection
    # step never sees them.
    engineered_df = engineered_df.join(leakage_df, how="left")

    train_df, test_df = engineer.train_test_split_data(engineered_df)
    iv_summary = engineer.fit_woe_and_select_features(train_df)
    print(iv_summary.to_string(index=False))
    iv_summary.to_csv(os.path.join(config.REPORTS_DIR, "information_value_summary.csv"), index=False)

    train_woe = engineer.transform_to_woe(train_df)
    test_woe = engineer.transform_to_woe(test_df)
    print(f"Selected {len(engineer.selected_features)} features for the scorecard/PD model.")

    # ------------------------------------------------------------------
    # Phase 5: Credit Scorecard Development
    # ------------------------------------------------------------------
    print("\n=== PHASE 5: CREDIT SCORECARD DEVELOPMENT ===")
    scorecard = ScorecardModel()
    scorecard.fit(train_woe, train_df["default_flag"].values)

    test_scores = scorecard.predict_score(test_woe)
    test_grades = scorecard.assign_risk_grade(test_scores)
    print(f"Example scored borrower: score={test_scores[0]}, risk grade={test_grades[0]}")

    # ------------------------------------------------------------------
    # Phase 6: PD Modeling
    # ------------------------------------------------------------------
    print("\n=== PHASE 6: PD MODELING ===")
    woe_feature_names = list(train_woe.columns)
    train_model_df = pd.concat([train_df.reset_index(drop=True), train_woe.reset_index(drop=True)], axis=1)
    test_model_df = pd.concat([test_df.reset_index(drop=True), test_woe.reset_index(drop=True)], axis=1)

    pd_model = PDModel(feature_names=woe_feature_names, model_type="logistic_regression")
    pd_model.fit(train_model_df, train_model_df["default_flag"].values)
    test_pd_predictions = pd_model.predict(test_model_df)

    validator = ModelValidator()
    auc = validator.compute_auc(test_model_df["default_flag"].values, test_pd_predictions)
    gini = validator.compute_gini(test_model_df["default_flag"].values, test_pd_predictions)
    ks = validator.compute_ks_statistic(test_model_df["default_flag"].values, test_pd_predictions)
    print(f"PD model out-of-sample: AUC={auc:.4f}, Gini={gini:.4f}, KS={ks:.4f}")

    # ------------------------------------------------------------------
    # Phase 7 & 8: LGD and EAD modeling (on defaulted loans only)
    # ------------------------------------------------------------------
    print("\n=== PHASE 7-8: LGD AND EAD MODELING ===")
    defaulted_train = train_model_df[train_model_df["default_flag"] == 1].reset_index(drop=True)
    defaulted_test = test_model_df[test_model_df["default_flag"] == 1].reset_index(drop=True)

    lgd_features = ["loan_amnt", "int_rate", "annual_inc", "dti", "fico_score"]
    lgd_features = [f for f in lgd_features if f in defaulted_train.columns]

    # I compute the observed LGD target directly from the outstanding
    # exposure at default (out_prncp) and the recoveries collected after
    # default - both of which came back into scope via `leakage_df`
    # above. This is a legitimate use of these fields: I am building the
    # TARGET for a model that only ever runs on already-defaulted loans,
    # not feeding them in as a PD feature.
    observed_lgd_train = LGDModel.compute_observed_lgd(
        defaulted_train["out_prncp"].values, defaulted_train["recoveries"].values
    )

    lgd_model = LGDModel(feature_names=lgd_features, model_type="linear_regression")
    lgd_model.fit(defaulted_train, observed_lgd_train)
    predicted_lgd = lgd_model.predict(defaulted_test) if len(defaulted_test) > 0 else pd.Series([]).values
    print(f"LGD model fitted on {len(defaulted_train)} defaulted loans.")

    ead_features = ["loan_amnt", "installment", "int_rate"]
    ead_features = [f for f in ead_features if f in defaulted_train.columns]
    ead_model = EADModel(feature_names=ead_features, model_type="linear_regression")
    ead_model.fit(defaulted_train, defaulted_train["out_prncp"].values)
    print(f"EAD model fitted on {len(defaulted_train)} defaulted loans.")

    # ------------------------------------------------------------------
    # Phase 9: Basel Credit Risk Analytics
    # ------------------------------------------------------------------
    print("\n=== PHASE 9: BASEL CREDIT RISK ANALYTICS ===")
    portfolio_pd = test_pd_predictions
    portfolio_lgd = pd.Series([0.45] * len(test_model_df)).values
    portfolio_ead = test_model_df["loan_amnt"].values

    engine = BaselEngine()
    detail, totals = engine.calculate_portfolio_metrics(portfolio_pd, portfolio_lgd, portfolio_ead)
    capital = engine.capital_requirements_from_rwa(totals["total_irb_rwa"])

    print(f"Portfolio Expected Loss: ${totals['total_expected_loss']:,.0f}")
    print(f"Portfolio IRB RWA: ${totals['total_irb_rwa']:,.0f}")
    print(f"Portfolio Standardized RWA: ${totals['total_standardized_rwa']:,.0f}")
    print(f"CET1 requirement: ${capital['cet1_requirement']:,.0f}")

    detail.to_csv(os.path.join(config.REPORTS_DIR, "basel_per_loan_detail.csv"), index=False)

    # ------------------------------------------------------------------
    # Phase 11: Stress Testing
    # ------------------------------------------------------------------
    print("\n=== PHASE 11: STRESS TESTING ===")
    stress_tester = StressTester()
    stress_summary = stress_tester.run_all_scenarios(portfolio_pd, portfolio_lgd, portfolio_ead)
    print(stress_summary.to_string(index=False))
    stress_summary.to_csv(os.path.join(config.REPORTS_DIR, "stress_test_summary.csv"), index=False)

    print("\nPipeline complete. Reports written to data/reports/.")


if __name__ == "__main__":
    main()
