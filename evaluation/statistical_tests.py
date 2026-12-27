"""
Statistical tests supporting the dissertation's drift and comparison
claims:
  - ks_drift_test / chunked_ks_drift_matrix: reproduces the KS-test drift
    confirmation already established in EDA (significant p<0.01 between
    virtually all 15-day chunk pairs), generalized to any chunk size.
  - paired_score_ttest: compares two models' per-cycle scores (e.g.
    adaptive vs static, or model A vs model B) with a paired t-test.
"""

import numpy as np
import pandas as pd
from scipy import stats


def ks_drift_test(sample_a, sample_b):
    """Two-sample Kolmogorov-Smirnov test. Returns (statistic, p_value)."""
    stat, p = stats.ks_2samp(sample_a, sample_b)
    return float(stat), float(p)


def chunked_ks_drift_matrix(series: pd.Series, chunk_days: int, steps_per_day: int = 288):
    """
    Splits `series` into consecutive chunks of `chunk_days` and runs a
    pairwise KS-test across all chunk pairs, returning a DataFrame of
    p-values (rows/cols = chunk index).
    """
    chunk_size = chunk_days * steps_per_day
    n_chunks = len(series) // chunk_size
    chunks = [series.iloc[i * chunk_size:(i + 1) * chunk_size].values for i in range(n_chunks)]

    pmat = np.ones((n_chunks, n_chunks))
    for i in range(n_chunks):
        for j in range(i + 1, n_chunks):
            _, p = ks_drift_test(chunks[i], chunks[j])
            pmat[i, j] = p
            pmat[j, i] = p

    return pd.DataFrame(pmat,
                         index=[f"chunk_{i}" for i in range(n_chunks)],
                         columns=[f"chunk_{i}" for i in range(n_chunks)])


def paired_score_ttest(scores_a, scores_b):
    """
    Paired t-test between two equal-length score series (e.g. adaptive
    vs static Score per matching deployment day). Returns (t_stat, p_value).
    """
    a = np.asarray(scores_a)
    b = np.asarray(scores_b)
    n = min(len(a), len(b))
    t_stat, p = stats.ttest_rel(a[:n], b[:n])
    return float(t_stat), float(p)
