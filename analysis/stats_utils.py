"""Shared statistical utilities and suite definitions for multi-algorithm publication comparisons."""

import warnings

import numpy as np
from scipy.stats import wilcoxon

from qsfoa.paths import RESULTS_CEC2017_DIR, RESULTS_CEC2022_DIR, RESULTS_CLASSICAL_DIR

SUITES = [
    {
        "name": "classical_d30",
        "label": "Classical (24)",
        "v5c_npz": RESULTS_CLASSICAL_DIR / "pub_final_30runs_d30_v5c_raw.npz",
        "tie_tol": 1e-15,
        "wilcoxon_zero_tol": 1e-15,
    },
    {
        "name": "cec2017_d10",
        "label": "CEC 2017 D=10 (29)",
        "v5c_npz": RESULTS_CEC2017_DIR / "pub_cec2017_d10_v5c_raw.npz",
        "tie_tol": 1e-8,
        "wilcoxon_zero_tol": 1e-12,
    },
    {
        "name": "cec2022_d10",
        "label": "CEC 2022 D=10 (12)",
        "v5c_npz": RESULTS_CEC2022_DIR / "pub_cec2022_d10_v5c_raw.npz",
        "tie_tol": 1e-8,
        "wilcoxon_zero_tol": 1e-12,
    },
    {
        "name": "cec2017_d30",
        "label": "CEC 2017 D=30 (29)",
        "v5c_npz": RESULTS_CEC2017_DIR / "pub_cec2017_d30_v5c_raw.npz",
        "tie_tol": 1e-8,
        "wilcoxon_zero_tol": 1e-12,
    },
    {
        "name": "cec2022_d20",
        "label": "CEC 2022 D=20 (12)",
        "v5c_npz": RESULTS_CEC2022_DIR / "pub_cec2022_d20_v5c_raw.npz",
        "tie_tol": 1e-8,
        "wilcoxon_zero_tol": 1e-12,
    },
]

FRIEDMAN_TIE_TOL = 1e-8
ALPHA = 0.05


def tie_aware_ranks(means_row, tol=FRIEDMAN_TIE_TOL):
    """Assign 1-based average ranks where |m_i - m_j| <= tol clusters are tied."""
    n = len(means_row)
    order = np.argsort(means_row, kind="mergesort")
    sorted_vals = means_row[order]
    ranks = np.empty(n, dtype=np.float64)

    start = 0
    while start < n:
        end = start
        while end + 1 < n and (sorted_vals[end + 1] - sorted_vals[start]) <= tol:
            end += 1
        avg_rank = 0.5 * ((start + 1) + (end + 1))
        for k in range(start, end + 1):
            ranks[order[k]] = avg_rank
        start = end + 1
    return ranks


def _compute_wilcoxon(qs_vals, other_vals, zero_tol):
    """Compute two-sided Wilcoxon signed-rank p-value safely."""
    if np.all(np.abs(other_vals - qs_vals) <= zero_tol):
        return 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = wilcoxon(other_vals, qs_vals, zero_method="wilcox", alternative="two-sided")
    p_val = float(res.pvalue)
    return 1.0 if np.isnan(p_val) else p_val


def _classify_sig(qs_mean, other_mean, p_val, tie_tol):
    """Return '+' if QSFOA_V5c beats competitor, '-' if worse, else '='."""
    if p_val < ALPHA and qs_mean < other_mean - tie_tol:
        return "+"
    if p_val < ALPHA and qs_mean > other_mean + tie_tol:
        return "-"
    return "="
