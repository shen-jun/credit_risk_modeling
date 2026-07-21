"""
File: src/features/woe_binning.py

This is the core of Phase 4 (Feature Engineering) that implements Weight
of Evidence (WOE) binning and Information Value (IV) calculation. I
built one class, WOEBinning, that fits a set of bin edges (or category
groupings) per feature against the binary default_flag target, then
transforms raw feature values into their WOE score.

I explain the full derivation of WOE and IV in docs/math_and_logic.tex.
In short, for a bin i:

    WOE_i = ln( (Good_i / Total_Good) / (Bad_i / Total_Bad) )
    IV_i  = (Good_i/Total_Good - Bad_i/Total_Bad) * WOE_i
    IV    = sum_i IV_i

A positive WOE means the bin has a higher share of goods than bads
relative to the portfolio average (safer than average); a negative WOE
means the opposite.
"""

import math
import numpy as np
import pandas as pd

from config import config
from src.utils.helpers import compute_woe_and_iv_for_bin, bucket_index


class WOEBinning:
    """
    I fit one instance of this class per numeric or categorical feature. It
    stores the fitted bin edges (numeric) or category-to-bin map
    (categorical), together with the WOE value computed for every bin, so
    it can transform new data consistently with what it learned on the
    training set.
    """

    def __init__(self, feature_name, n_bins=config.N_WOE_BINS, is_categorical=False):
        self.feature_name = feature_name
        self.n_bins = n_bins
        self.is_categorical = is_categorical
        self.bin_edges = None
        self.category_to_bin = None
        self.bin_woe_table = None
        self.information_value = None
        self.is_fitted = False

    def fit(self, feature_values, target_values):
        """
        I fit the bin boundaries and the WOE/IV table against the training
        data. For numeric features I use equal-frequency (quantile) bins,
        which is the standard approach in scorecard development because it
        guarantees every bin has a comparable number of observations. For
        categorical features every distinct category is its own bin.
        """
        target_values = list(target_values)
        total_good = 0
        total_bad = 0
        for t in target_values:
            if t == 0:
                total_good += 1
            else:
                total_bad += 1

        if self.is_categorical:
            self._fit_categorical(feature_values, target_values, total_good, total_bad)
        else:
            self._fit_numeric(feature_values, target_values, total_good, total_bad)

        self.is_fitted = True
        return self

    def _fit_numeric(self, feature_values, target_values, total_good, total_bad):
        feature_values = np.array(feature_values, dtype=float)

        quantile_points = np.linspace(0, 1, self.n_bins + 1)
        raw_edges = np.quantile(feature_values, quantile_points)

        # I remove duplicate edges (happens when a feature has many ties,
        # e.g. a flag-like variable), which would otherwise create empty
        # bins.
        edges = sorted(set(raw_edges.tolist()))
        if len(edges) < 2:
            edges = [feature_values.min(), feature_values.max() + 1e-6]
        edges[0] = -np.inf
        edges[-1] = np.inf
        self.bin_edges = edges

        n_actual_bins = len(edges) - 1
        good_counts = [0] * n_actual_bins
        bad_counts = [0] * n_actual_bins

        for value, target in zip(feature_values, target_values):
            b = bucket_index(value, edges)
            if target == 0:
                good_counts[b] += 1
            else:
                bad_counts[b] += 1

        self._build_woe_table(good_counts, bad_counts, total_good, total_bad, bin_labels=self._numeric_bin_labels(edges))

    def _fit_categorical(self, feature_values, target_values, total_good, total_bad):
        unique_categories = sorted(set(feature_values))
        self.category_to_bin = {cat: idx for idx, cat in enumerate(unique_categories)}

        n_actual_bins = len(unique_categories)
        good_counts = [0] * n_actual_bins
        bad_counts = [0] * n_actual_bins

        for value, target in zip(feature_values, target_values):
            b = self.category_to_bin[value]
            if target == 0:
                good_counts[b] += 1
            else:
                bad_counts[b] += 1

        self._build_woe_table(good_counts, bad_counts, total_good, total_bad, bin_labels=unique_categories)

    def _build_woe_table(self, good_counts, bad_counts, total_good, total_bad, bin_labels):
        rows = []
        total_iv = 0.0
        for i in range(len(good_counts)):
            woe, iv_contribution = compute_woe_and_iv_for_bin(
                good_counts[i], bad_counts[i], total_good, total_bad
            )
            total_iv += iv_contribution
            rows.append({
                "bin_label": bin_labels[i],
                "bin_index": i,
                "good_count": good_counts[i],
                "bad_count": bad_counts[i],
                "total_count": good_counts[i] + bad_counts[i],
                "woe": woe,
                "iv_contribution": iv_contribution,
            })

        self.bin_woe_table = pd.DataFrame(rows)
        self.information_value = total_iv

    @staticmethod
    def _numeric_bin_labels(edges):
        labels = []
        for i in range(len(edges) - 1):
            labels.append(f"[{edges[i]:.2f}, {edges[i+1]:.2f})")
        return labels

    def transform(self, feature_values):
        """
        I map every raw feature value onto the WOE value of the bin it
        falls into, using the bin edges / category map I learned in fit().
        """
        if not self.is_fitted:
            raise RuntimeError(f"WOEBinning for '{self.feature_name}' must be fit() before transform().")

        woe_lookup = dict(zip(self.bin_woe_table["bin_index"], self.bin_woe_table["woe"]))

        transformed = []
        if self.is_categorical:
            fallback_woe = self.bin_woe_table["woe"].mean()
            for value in feature_values:
                bin_idx = self.category_to_bin.get(value, None)
                if bin_idx is None:
                    transformed.append(fallback_woe)
                else:
                    transformed.append(woe_lookup[bin_idx])
        else:
            for value in feature_values:
                bin_idx = bucket_index(value, self.bin_edges)
                transformed.append(woe_lookup[bin_idx])

        return np.array(transformed)

    def interpret_iv_strength(self):
        """
        I classify the fitted feature's predictive strength using the
        conventional IV strength bands used across the credit scoring
        industry.
        """
        iv = self.information_value
        if iv < config.IV_WEAK_THRESHOLD:
            return "not predictive"
        elif iv < config.IV_MEDIUM_THRESHOLD:
            return "weak predictor"
        elif iv < config.IV_STRONG_THRESHOLD:
            return "medium predictor"
        elif iv < 0.5:
            return "strong predictor"
        else:
            return "suspiciously strong (check for leakage)"
