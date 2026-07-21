"""
File: tests/test_woe_binning.py

I test the WOE/IV math both directly (against hand-computed values using
the `tiny_woe_bin_counts` fixture) and through the fitted WOEBinning
class on a small synthetic feature.
"""

import math
import numpy as np

from src.utils.helpers import compute_woe_and_iv_for_bin
from src.features.woe_binning import WOEBinning


def test_woe_formula_matches_hand_calculation(tiny_woe_bin_counts):
    good_counts = tiny_woe_bin_counts["good_counts"]
    bad_counts = tiny_woe_bin_counts["bad_counts"]
    total_good = sum(good_counts)
    total_bad = sum(bad_counts)

    # I hand-compute bin 0 myself: good=180/500=0.36, bad=20/150=0.1333...
    # WOE = ln(0.36 / 0.13333) = ln(2.7) = 0.99325...
    woe_0, iv_0 = compute_woe_and_iv_for_bin(good_counts[0], bad_counts[0], total_good, total_bad)
    expected_woe_0 = math.log((180 / 500) / (20 / 150))
    expected_iv_0 = (180 / 500 - 20 / 150) * expected_woe_0

    assert abs(woe_0 - expected_woe_0) < 1e-9
    assert abs(iv_0 - expected_iv_0) < 1e-9


def test_total_iv_equals_sum_of_bin_contributions(tiny_woe_bin_counts):
    good_counts = tiny_woe_bin_counts["good_counts"]
    bad_counts = tiny_woe_bin_counts["bad_counts"]
    total_good = sum(good_counts)
    total_bad = sum(bad_counts)

    total_iv = 0.0
    for g, b in zip(good_counts, bad_counts):
        _, iv_contribution = compute_woe_and_iv_for_bin(g, b, total_good, total_bad)
        total_iv += iv_contribution

    # I know from the monotonically worsening good:bad ratio across these
    # four bins that this feature should be a "medium" or "strong"
    # predictor (IV clearly above the 0.10 threshold).
    assert total_iv > 0.10


def test_woe_binning_fit_and_transform_numeric_feature():
    rng = np.random.RandomState(0)
    n = 400

    # I build a feature that is PERFECTLY separating: values below 50
    # are always good, values at/above 50 are always bad. A correctly
    # implemented WOE transform must give the low-value bins a positive
    # WOE (safer than average) and the high-value bins a negative WOE.
    feature_values = np.concatenate([rng.uniform(0, 50, n // 2), rng.uniform(50, 100, n // 2)])
    target_values = np.concatenate([np.zeros(n // 2), np.ones(n // 2)]).astype(int)

    transformer = WOEBinning("test_feature", n_bins=5, is_categorical=False)
    transformer.fit(feature_values, target_values)

    lowest_bin_woe = transformer.bin_woe_table.iloc[0]["woe"]
    highest_bin_woe = transformer.bin_woe_table.iloc[-1]["woe"]

    assert lowest_bin_woe > highest_bin_woe
    assert transformer.information_value > 0.30  # near-perfect separation -> very high IV


def test_woe_binning_categorical_transform_is_consistent():
    categories = ["A", "A", "A", "B", "B", "C", "C", "C", "C"]
    target = [0, 0, 1, 1, 1, 0, 0, 0, 1]

    transformer = WOEBinning("category_feature", is_categorical=True)
    transformer.fit(categories, target)

    transformed = transformer.transform(["A", "B", "C"])
    assert len(transformed) == 3
    # Category 'C' has the best good:bad ratio (3 good out of 4) so it
    # should have the highest (most positive) WOE of the three.
    assert transformed[2] == max(transformed)
