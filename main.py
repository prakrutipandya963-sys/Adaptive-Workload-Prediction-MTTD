"""
Convenience entry point — runs all three horizons sequentially.
For individual runs, use experiments/run_5min.py, run_1hr.py, or
run_1day.py directly instead.

Before running this, make sure DATA/processed/ has been generated:
    python preprocessing/make_splits.py
"""

import os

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

    print("\nAll horizons complete. Generating cross-horizon summary plots...")
    summarize_results()


if __name__ == "__main__":
    main()
