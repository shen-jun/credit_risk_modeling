"""
File: src/utils/helpers.py

I collect small, reusable numerical helper functions here that are used
by more than one module across the platform. I deliberately wrote these
as explicit loops rather than one-line numpy vector calls in the cases
where I think showing the underlying arithmetic step by step helps
whoever reads this code understand exactly what is being computed - this
is a modeling codebase, not a performance-critical production service, so
I prioritize transparency of the math over shaving microseconds.
"""

import math
import numpy as np


def clip_values(values, lower_bound, upper_bound):
    """
    I clip every value in a list/array/Series into [lower_bound, upper_bound].

    I wrote this as an explicit loop instead of np.clip(...) because I want
    the boundary logic to be fully visible: any value below the floor gets
    pulled up to the floor, any value above the ceiling gets pulled down to
    the ceiling, and everything else is left untouched.
    """
    clipped = []
    for v in values:
        if v < lower_bound:
            clipped.append(lower_bound)
        elif v > upper_bound:
            clipped.append(upper_bound)
        else:
            clipped.append(v)
    return np.array(clipped)


def safe_log_odds(p, epsilon=1e-6):
    """
    I compute ln(p / (1-p)), the logit function, guarding against p being
    exactly 0 or 1 (which would blow up to -inf/+inf). I clip the
    probability into (epsilon, 1-epsilon) first.
    """
    if p <= 0:
        p = epsilon
    if p >= 1:
        p = 1 - epsilon
    return math.log(p / (1.0 - p))


def compute_woe_and_iv_for_bin(good_count, bad_count, total_good, total_bad, epsilon=0.5):
    """
    I compute the Weight of Evidence and the bin's contribution to the
    Information Value for a single bin of a feature.

    WOE_bin = ln( (good_count / total_good) / (bad_count / total_bad) )
    IV_bin  = (good_count/total_good - bad_count/total_bad) * WOE_bin

    I add a small epsilon adjustment to good_count and bad_count when
    either is zero, which is the standard fix used in credit scoring
    practice to avoid a division by zero or a log of zero.
    """
    if good_count == 0:
        good_count = epsilon
    if bad_count == 0:
        bad_count = epsilon

    dist_good = good_count / total_good
    dist_bad = bad_count / total_bad

    woe = math.log(dist_good / dist_bad)
    iv_contribution = (dist_good - dist_bad) * woe

    return woe, iv_contribution


def points_from_log_odds(log_odds, offset, factor):
    """
    Standard points-to-double-odds (PDO) scorecard transform:
        score = offset + factor * log_odds
    """
    return offset + factor * log_odds


def cumulative_distribution(sorted_scores, sorted_labels, label_value):
    """
    I build a cumulative distribution of `sorted_scores` restricted to the
    rows whose label equals `label_value`, walking through the sorted list
    one observation at a time. This is the building block I use for the
    Kolmogorov-Smirnov (KS) statistic in the validation module: I need the
    cumulative % of goods and the cumulative % of bads at every score
    threshold, and computing that with an explicit running counter makes
    the KS logic transparent.
    """
    total_in_class = 0
    for lbl in sorted_labels:
        if lbl == label_value:
            total_in_class += 1

    if total_in_class == 0:
        return [0.0 for _ in sorted_scores]

    cumulative = []
    running_count = 0
    for lbl in sorted_labels:
        if lbl == label_value:
            running_count += 1
        cumulative.append(running_count / total_in_class)

    return cumulative


def bucket_index(value, bin_edges):
    """
    I return the index of the bin that `value` falls into, given a sorted
    list of bin edges (length n_bins + 1). I walk the edges in order rather
    than using np.digitize so the boundary rule (left-inclusive,
    right-exclusive, except the very last bin which is closed on both
    ends) is explicit and easy to audit.
    """
    n_bins = len(bin_edges) - 1
    for i in range(n_bins):
        lower = bin_edges[i]
        upper = bin_edges[i + 1]
        if i == n_bins - 1:
            if lower <= value <= upper:
                return i
        else:
            if lower <= value < upper:
                return i
    # I route anything outside the observed training range into the
    # nearest edge bin rather than raising an error, since production
    # scoring data will occasionally fall outside the training range.
    if value < bin_edges[0]:
        return 0
    return n_bins - 1
