"""
File: src/validation/model_validation.py

This is Phase 10 (Model Validation). I implement the standard suite of
discrimination, calibration and stability metrics a model risk
management function would require before a PD model is approved for
regulatory use: ROC/AUC, the Kolmogorov-Smirnov (KS) statistic, Gini,
the Population Stability Index (PSI), the Characteristic Stability Index
(CSI), and a calibration (predicted-vs-actual) table.

I hand-roll KS, PSI and CSI as explicit bucket loops rather than calling
a library function for them, since these metrics are fundamentally about
walking through sorted buckets and accumulating counts - writing the
loop out is, in my opinion, the clearest way to show exactly what the
statistic means.
"""

import math
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve, precision_score, recall_score

from src.utils.helpers import cumulative_distribution, bucket_index


class ModelValidator:
    """
    I use this class to compute every validation metric for a fitted PD
    (or scorecard) model, given the true binary outcome and the model's
    predicted probability/score.
    """

    def compute_auc(self, y_true, y_score):
        """Area under the ROC curve, computed with scikit-learn's implementation."""
        return roc_auc_score(y_true, y_score)

    def compute_gini(self, y_true, y_score):
        """
        Gini coefficient = 2*AUC - 1. This is the standard relationship
        between the Gini coefficient used in credit scoring and the AUC
        used in general machine learning; I derive why in
        docs/math_and_logic.tex.
        """
        auc = self.compute_auc(y_true, y_score)
        return 2 * auc - 1

    def compute_ks_statistic(self, y_true, y_score):
        """
        Kolmogorov-Smirnov statistic: the maximum absolute distance
        between the cumulative distribution of scores among the GOOD
        population and the cumulative distribution of scores among the
        BAD population.

        I sort observations by score ascending, walk through them one at
        a time while tracking the running cumulative fraction of goods
        seen so far and the running cumulative fraction of bads seen so
        far, and report the largest gap between the two curves.
        """
        order = np.argsort(y_score)
        sorted_labels = np.array(y_true)[order]
        sorted_scores = np.array(y_score)[order]

        cum_good = cumulative_distribution(sorted_scores, sorted_labels, label_value=0)
        cum_bad = cumulative_distribution(sorted_scores, sorted_labels, label_value=1)

        max_gap = 0.0
        for g, b in zip(cum_good, cum_bad):
            gap = abs(g - b)
            if gap > max_gap:
                max_gap = gap

        return max_gap

    def compute_precision_recall(self, y_true, y_pred_binary):
        precision = precision_score(y_true, y_pred_binary, zero_division=0)
        recall = recall_score(y_true, y_pred_binary, zero_division=0)
        return precision, recall

    def compute_psi(self, expected_values, actual_values, n_bins=10):
        """
        Population Stability Index: measures how much the DISTRIBUTION of
        a score (or any feature) has shifted between a baseline
        ("expected", e.g. development sample) population and a current
        ("actual", e.g. recent production) population.

            PSI = sum_i (actual_pct_i - expected_pct_i) * ln(actual_pct_i / expected_pct_i)

        I build the bin edges from the expected (baseline) distribution's
        deciles, then count how many expected and actual observations
        fall into each of those fixed bins.

        Rule of thumb I follow: PSI < 0.10 -> stable; 0.10-0.25 -> minor
        shift, monitor; > 0.25 -> significant shift, investigate/retrain.
        """
        expected_values = np.array(expected_values, dtype=float)
        actual_values = np.array(actual_values, dtype=float)

        quantile_points = np.linspace(0, 1, n_bins + 1)
        edges = sorted(set(np.quantile(expected_values, quantile_points).tolist()))
        if len(edges) < 2:
            edges = [expected_values.min(), expected_values.max() + 1e-6]
        edges[0] = -np.inf
        edges[-1] = np.inf

        n_actual_bins = len(edges) - 1
        expected_counts = [0] * n_actual_bins
        actual_counts = [0] * n_actual_bins

        for v in expected_values:
            expected_counts[bucket_index(v, edges)] += 1
        for v in actual_values:
            actual_counts[bucket_index(v, edges)] += 1

        n_expected_total = len(expected_values)
        n_actual_total = len(actual_values)

        psi_total = 0.0
        bin_details = []
        for i in range(n_actual_bins):
            expected_pct = max(expected_counts[i] / n_expected_total, 1e-6)
            actual_pct = max(actual_counts[i] / n_actual_total, 1e-6)
            bin_psi = (actual_pct - expected_pct) * math.log(actual_pct / expected_pct)
            psi_total += bin_psi
            bin_details.append({
                "bin_index": i,
                "expected_pct": expected_pct,
                "actual_pct": actual_pct,
                "bin_psi": bin_psi,
            })

        return psi_total, pd.DataFrame(bin_details)

    def compute_csi_for_features(self, expected_df, actual_df, feature_names, n_bins=10):
        """
        Characteristic Stability Index: I apply the exact same PSI
        machinery above, one feature (characteristic) at a time, so I can
        see which individual input variables have drifted between the
        development sample and a current sample - not just the final
        score.
        """
        results = []
        for feature_name in feature_names:
            csi_value, _ = self.compute_psi(
                expected_df[feature_name].values,
                actual_df[feature_name].values,
                n_bins=n_bins,
            )
            results.append({"feature": feature_name, "csi": csi_value})
        return pd.DataFrame(results).sort_values("csi", ascending=False).reset_index(drop=True)

    def compute_calibration_table(self, y_true, predicted_pd, n_bins=10):
        """
        I group loans into deciles of predicted PD and compare, within
        each decile, the AVERAGE predicted PD against the OBSERVED
        default rate. A well-calibrated model has these two columns close
        to each other in every decile.
        """
        df = pd.DataFrame({"y_true": y_true, "predicted_pd": predicted_pd})
        df = df.sort_values("predicted_pd").reset_index(drop=True)

        n = len(df)
        bin_size = max(n // n_bins, 1)

        rows = []
        for bin_number in range(n_bins):
            start = bin_number * bin_size
            end = start + bin_size if bin_number < n_bins - 1 else n
            if start >= n:
                break
            bin_slice = df.iloc[start:end]

            avg_predicted = bin_slice["predicted_pd"].mean()
            observed_default_rate = bin_slice["y_true"].mean()
            rows.append({
                "decile": bin_number + 1,
                "n_obs": len(bin_slice),
                "avg_predicted_pd": avg_predicted,
                "observed_default_rate": observed_default_rate,
                "calibration_gap": avg_predicted - observed_default_rate,
            })

        return pd.DataFrame(rows)
