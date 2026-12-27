"""
Entry point for the 5-minute horizon experiment (1 step ahead).
Run from the project root:  python experiments/run_5min.py
"""

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.mttd_pipeline import run_mttd

if __name__ == "__main__":
    results_df = run_mttd(horizon_steps=1, horizon_name="5min")
    print("\nDone. Summary:")
    print(results_df[["cycle", "day", "active_model", "score", "retrained"]].to_string(index=False))
