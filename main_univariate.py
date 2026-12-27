"""
Univariate-variant entry point — runs all three horizons using ONLY
total_requests' own history (see config.UNIVARIATE_FEATURE_COLS) instead
of the full 29-feature multivariate set.

IMPORTANT: the env var MUST be set before `config` (or anything that
imports it) is first imported in this process — config.py reads it once
at import time and bakes FEATURE_COLS/RESULTS_DIR from it. That's why
this file sets os.environ FIRST, then imports pipeline modules.

Run from the project root:  python main_univariate.py
Results land in results/univariate/<horizon>/ — separate from the
existing results/multivariate/<horizon>/ from your original runs, so
neither overwrites the other.

To compare the two afterward:  python evaluation/compare_variants.py
"""

import os
os.environ["MTTD_FEATURE_VARIANT"] = "univariate"

import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from pipeline.mttd_pipeline import run_mttd
from evaluation.result_summary import main as summarize_results

HORIZONS = [
    (1, "5min"),
    (12, "1hr"),
    (288, "1day"),
]


def main():
    if not os.path.exists("DATA/processed/train.csv"):
        raise FileNotFoundError(
            "DATA/processed/train.csv not found. Run "
            "`python preprocessing/make_splits.py` first."
        )

    for steps, name in HORIZONS:
        run_mttd(horizon_steps=steps, horizon_name=name)

    print("\nAll horizons complete (univariate). Generating cross-horizon summary plots...")
    summarize_results()


if __name__ == "__main__":
    main()
