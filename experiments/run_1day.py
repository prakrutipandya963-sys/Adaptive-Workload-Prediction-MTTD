"""
Entry point for the 1-day horizon experiment (288 steps ahead).
Run from the project root:  python experiments/run_1day.py
"""

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.mttd_pipeline import run_mttd

if __name__ == "__main__":
    results_df = run_mttd(horizon_steps=288, horizon_name="1day")
    print("\nDone. Summary:")
    print(results_df[["cycle", "day", "active_model", "score", "retrained"]].to_string(index=False))
