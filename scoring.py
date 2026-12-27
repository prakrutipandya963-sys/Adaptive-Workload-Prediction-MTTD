"""
Backward-compatible shim: re-exports evaluation.metrics functions under
the original scoring.py names, and keeps the threshold Eq. 5/6 helpers
available at top level for any script that imports from `scoring` directly.
The canonical implementations now live in evaluation/metrics.py and
pipeline/threshold_manager.py — this file just avoids breaking older
import paths.
"""

from evaluation.metrics import rmse, mae, performance_score  # noqa: F401
import config as cfg


def threshold_cycle1(score_test, l1=cfg.L1):
    """Eq. 5 — threshold for the first deployment cycle."""
    return score_test + (l1 * score_test)


def threshold_cycle2(score_cycle1, l2=cfg.L2):
    """Eq. 6 — tighter threshold for the second successive cycle (error amplification)."""
    return score_cycle1 + (l2 * score_cycle1)
