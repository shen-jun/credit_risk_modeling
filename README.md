# Advanced Credit Risk Modeling for Basel: PD, LGD & EAD

I built this project as an end-to-end Basel-compliant credit risk modeling platform for a retail
consumer loan portfolio (the Lending Club loan-level dataset schema). It covers every phase from raw
data cleaning through Weight-of-Evidence feature engineering, credit scorecard development, PD/LGD/EAD
modeling, the full Basel II/III IRB capital calculation, model validation, and macroeconomic stress
testing. This README explains how I organized the codebase and what every file does; the full
mathematical derivations behind the code live in `docs/math_and_logic.tex`.

## Table of contents

1. [Why the data is synthetic by default](#why-the-data-is-synthetic-by-default)
2. [Project structure](#project-structure)
3. [How to run this project](#how-to-run-this-project)
4. [What each module does](#what-each-module-does)
5. [Design decisions I want to explain](#design-decisions-i-want-to-explain)
6. [Running the tests](#running-the-tests)

## Why the data is synthetic by default

This project is built around the Kaggle "Lending Club Loan Data" dataset. I do not ship that CSV
inside this repository: it requires a Kaggle account to download, it is several hundred megabytes, and
I do not hold redistribution rights over it. Instead, `src/data/data_loader.py` first checks for a real
file at `data/raw/lending_club_loans.csv`; if the user has downloaded it themselves and placed it there,
the pipeline uses it directly. If it is not present, `DataLoader.generate_synthetic_lending_club_data`
builds a synthetic portfolio with the exact same column schema and the same directional risk
relationships (lower FICO, higher DTI, higher interest rate all increase simulated default risk), so
every phase of the pipeline - cleaning, WOE/IV, scorecard, PD/LGD/EAD, the Basel engine, validation, and
stress testing - runs end to end and is fully unit-testable without the real file. If I ever run this
against the real Kaggle export, I do not need to change a single line of downstream code; only
`DataLoader.load()`'s file-existence check matters.

## Project structure

```
credit_risk_modeling/
├── README.md                          <- this file
├── requirements.txt                   <- pinned Python dependencies
├── main.py                            <- end-to-end pipeline entry point
├── config/
│   └── config.py                      <- every constant/path/regulatory parameter, in one place
├── docs/
│   └── math_and_logic.tex             <- full mathematical derivation of every formula I implement
├── data/
│   ├── raw/                           <- place the real Kaggle CSV here (optional)
│   ├── processed/                     <- cleaned modeling dataset gets written here
│   └── reports/                       <- Basel/IV/stress-test reports get written here
├── src/
│   ├── data/
│   │   ├── data_loader.py             <- Phase 1: data collection (real file or synthetic generator)
│   │   └── data_cleaner.py            <- Phase 2: cleaning, leakage removal, target construction
│   ├── features/
│   │   ├── woe_binning.py             <- WOE/IV calculation engine (Phase 4 core)
│   │   └── feature_engineering.py     <- derived features, feature selection, train/test split
│   ├── scorecard/
│   │   └── scorecard_model.py         <- Phase 5: logistic scorecard + PDO points scaling
│   ├── models/
│   │   ├── base_model.py              <- abstract base class every risk model inherits from
│   │   ├── pd_model.py                <- Phase 6: Probability of Default models
│   │   ├── lgd_model.py               <- Phase 7: Loss Given Default models
│   │   └── ead_model.py               <- Phase 8: Exposure at Default models
│   ├── basel/
│   │   └── basel_engine.py            <- Phase 9: the Basel IRB capital engine (the core of this project)
│   ├── validation/
│   │   └── model_validation.py        <- Phase 10: AUC/Gini/KS/PSI/CSI/calibration
│   ├── stress_testing/
│   │   └── stress_test.py             <- Phase 11: single-factor macroeconomic stress scenarios
│   └── utils/
│       ├── helpers.py                 <- small shared numerical helpers (WOE math, clipping, etc.)
│       └── stat_functions.py          <- my own normal CDF / inverse CDF (no scipy dependency)
└── tests/
    ├── conftest.py                    <- shared pytest fixtures
    ├── test_data_cleaner.py
    ├── test_woe_binning.py
    ├── test_scorecard_model.py
    ├── test_pd_model.py
    ├── test_lgd_model.py
    ├── test_ead_model.py
    ├── test_basel_engine.py           <- the most important test file: verifies Basel math accuracy
    ├── test_validation.py
    └── test_stress_test.py
```

## How to run this project

```bash
python -m venv venv
source venv/bin/activate          # on Windows: venv\Scripts\activate
pip install -r requirements.txt

# optional: place the real Kaggle CSV at data/raw/lending_club_loans.csv
# otherwise the pipeline falls back to my synthetic generator automatically

python main.py                    # runs every phase end to end and writes reports to data/reports/
pytest tests/ -v                  # runs the full unit test suite
```

`main.py` prints a short summary after each phase (dataset shape and default rate, selected features
and their Information Value, an example scored borrower, PD model AUC/Gini/KS, LGD/EAD model fit
statistics, the portfolio's Basel Expected Loss / RWA / CET1 requirement, and the full stress test
scenario comparison table), and writes the cleaned dataset, the IV summary, the per-loan Basel detail
table, and the stress test summary as CSV files under `data/reports/` and `data/processed/`.

## What each module does

### `src/data/data_loader.py` - `DataLoader`
Loads the raw loan-level data, either from a real CSV or from my schema-faithful synthetic generator
(see above). This is Phase 1 of the assignment brief.

### `src/data/data_cleaner.py` - `DataCleaner`
Phase 2. I run seven explicit, individually testable cleaning steps in a fixed order:
`convert_data_types` (strips `%` and `months` suffixes, coerces IDs), `remove_duplicates` (exact-row
and duplicate-ID checks), `build_target_variable` (constructs the binary `default_flag` from
`loan_status` text and drops loans whose outcome is still censored, e.g. `Current`),
`handle_missing_values` (median imputation for numeric columns, `'Unknown'` for categorical columns),
`handle_outliers` (a wide IQR fence, winsorizing rather than deleting), `remove_data_leakage` (drops
every column only observable after the outcome is known, e.g. `recoveries`, `total_pymnt`, `out_prncp`
- but stashes them in `self.leakage_data` first, since the LGD/EAD models legitimately need them later
to build their targets), and `encode_categorical_variables` (builds an explicit integer mapping per
category). `run_full_cleaning_pipeline` chains all seven in the correct order.

### `src/features/woe_binning.py` - `WOEBinning`
The core of Phase 4. One instance per feature. `fit()` bins the feature (equal-frequency deciles for
numeric features, one bin per category for categorical features) against the binary target and computes
the Weight of Evidence and Information Value for every bin. `transform()` maps new raw values onto their
fitted WOE score. `interpret_iv_strength()` classifies the feature using the standard credit-scoring IV
bands (not predictive / weak / medium / strong / suspiciously strong).

### `src/features/feature_engineering.py` - `FeatureEngineer`
Wraps `WOEBinning` across every candidate feature: derives a few engineered ratios
(installment-to-income, loan-to-income, credit-lines-per-year-employed), fits WOE/IV for every
candidate, keeps only features clearing the minimum IV bar, checks pairwise correlation among the
WOE-transformed features to flag multicollinearity, and performs a stratified train/test split.

### `src/scorecard/scorecard_model.py` - `ScorecardModel`
Phase 5. Fits a logistic regression on the WOE-transformed features, then rescales the fitted log-odds
onto a Points-to-Double-Odds (PDO) score using the standard retail-scorecard convention (I derive the
Factor/Offset formulas in `docs/math_and_logic.tex`). Also assigns a letter risk grade (A best, G worst)
from the numeric score using fixed cut points.

### `src/models/base_model.py` - `BaseRiskModel`
The abstract base class every risk model (`PDModel`, `LGDModel`, `EADModel`) inherits from. It defines
the shared `fit`/`predict` contract, feature-selection validation, and pickling. This is the piece of
OOP design that lets `src/basel/basel_engine.py` consume PD/LGD/EAD numbers without caring which
specific algorithm produced them.

### `src/models/pd_model.py` - `PDModel`
Phase 6. Wraps logistic regression, decision tree, random forest, or XGBoost behind one interface
(`model_type` switch). `predict()` returns `P(default=1)` for every row. `get_feature_importance()`
extracts either absolute logistic coefficients or the tree-based `feature_importances_`.

### `src/models/lgd_model.py` - `LGDModel`
Phase 7. Wraps linear regression, random forest, or XGBoost regressors. Trained only on defaulted loans.
`compute_observed_lgd` is a static method that builds the training target,
`LGD = 1 - Recoveries/ExposureAtDefault`, handling the zero-exposure and recovery-rate>100% edge cases
explicitly. Every prediction is clipped into `[0,1]`.

### `src/models/ead_model.py` - `EADModel`
Phase 8. Wraps linear regression, random forest, or gradient boosting regressors. Enforces two business
rules on every prediction: EAD cannot be negative, and (when a cap is supplied) EAD cannot exceed the
loan's original funded amount.

### `src/basel/basel_engine.py` - `BaselEngine`
Phase 9, and the heart of this project. Implements the Basel II/III IRB Asymptotic Single Risk Factor
capital formula for retail exposures: the PD-dependent retail asset correlation, the unit capital
requirement K, Expected Loss, Unexpected Loss, IRB Risk-Weighted Assets, the Standardized Approach
comparison (flat 75% risk weight), the CET1/Tier 1/Total Capital requirement conversion, and the
provision shortfall/surplus test. `calculate_portfolio_metrics` loops over the portfolio loan by loan so
the calculation reads exactly like the regulatory formula, rather than as one opaque vectorized
expression. I do not depend on `scipy` anywhere in this module - see
[Design decisions I want to explain](#design-decisions-i-want-to-explain) below.

### `src/validation/model_validation.py` - `ModelValidator`
Phase 10. Computes AUC, Gini (`= 2*AUC - 1`), the Kolmogorov-Smirnov statistic (hand-rolled as an
explicit cumulative-distribution walk), the Population Stability Index and Characteristic Stability
Index (bucket-based distribution comparison), and a decile-based calibration table
(predicted PD vs. observed default rate).

### `src/stress_testing/stress_test.py` - `StressTester`
Phase 11. Applies a single-factor Z-score shift to each loan's PD (anchored so the "baseline"/no-stress
scenario reproduces today's PD exactly - see the design note below), applies a per-scenario LGD haircut,
and feeds both back into `BaselEngine` to get the stressed Expected Loss / RWA / capital impact for five
pre-defined macro scenarios (baseline, moderate recession, high unemployment, interest rate shock,
severe recession).

### `src/utils/stat_functions.py`
My own implementation of the standard normal CDF (`norm_cdf`, exact via `math.erf`) and its inverse
(`norm_ppf`, Peter Acklam's rational approximation plus one Halley refinement step), used everywhere the
Basel formula needs `N(.)` or `G(.)`.

### `src/utils/helpers.py`
Small, explicit, loop-based numerical helpers shared across modules: value clipping, the WOE/IV
per-bin formula, the PDO points transform, cumulative distribution walks (used by the KS statistic), and
explicit bin-edge lookup.

## Design decisions I want to explain

**Why no `scipy` dependency.** The single most consequential calculation in this whole project is the
Basel capital formula, and it needs the standard normal CDF and its inverse. Rather than importing
`scipy.stats.norm`, I implemented both myself in `src/utils/stat_functions.py` using only the Python
standard library (`math.erf` for the CDF - exact, not an approximation - and Peter Acklam's rational
approximation plus a Halley refinement step for the inverse, accurate to machine precision). I wanted
the most important number in this project to come from code I can fully read and audit, not a compiled
external library call.

**Why the stress test uses a different formula than the Basel capital calculation.** I explain this at
length in `docs/math_and_logic.tex`, Section 7, but the short version: the Basel worst-case-default-rate
formula is a conditional-PD-given-Z formula, and by Jensen's inequality it does not return the base PD
when Z=0. That is correct for its intended regulatory purpose (PD is the average of WCDR over the
distribution of Z, not WCDR at Z's average), but it is the wrong tool for a scenario-comparison stress
test, where I need my baseline scenario to exactly reproduce today's reported PD. I use a simpler
single-factor Z-score shift instead, which is anchored at Z=0 by construction, while still reusing the
same retail asset-correlation formula as the Basel engine.

**Why leakage columns aren't simply deleted.** `DataCleaner.remove_data_leakage` drops post-outcome
columns (`recoveries`, `out_prncp`, `total_pymnt`, ...) from the PD feature set, since a PD model must
never see information that is only observable after the loan has already defaulted. But the LGD and EAD
models legitimately need exactly those fields - not as features, but to construct their training
targets, and only on the subset of loans that actually defaulted. So `DataCleaner` stashes the dropped
columns in `self.leakage_data` (same row index as the returned DataFrame) rather than discarding them,
and `main.py` re-joins them back in specifically for LGD/EAD target construction.

**Why I use explicit loops instead of full vectorization in several places.** This is a modeling
codebase meant to be read and audited, not a latency-critical production service. Wherever a calculation
represents a genuine business or statistical rule (the Basel per-loan capital calculation, the WOE bin
construction, the KS cumulative-distribution walk, the outlier-capping logic), I wrote it as an explicit
loop so the exact sequence of arithmetic matches the formula in `docs/math_and_logic.tex` line for line.

## Running the tests

```bash
pytest tests/ -v
```

I want to flag `tests/test_basel_engine.py` specifically: every expected value in that file is computed
independently inside the test itself (re-deriving the formula from `math`/`stat_functions` primitives),
not by calling the engine's own sub-methods to check the engine's own sub-methods - I wanted a test that
would actually catch a mistake in my formula, not just confirm the code is internally consistent with
itself. I validated every formula in this project against hand-computed reference values while building
it (documented inline in the test files), including the Basel capital formula, the WOE/IV formulas, the
PDO scorecard scaling, the KS/PSI statistics, and the stress test's baseline-reproduction property.
