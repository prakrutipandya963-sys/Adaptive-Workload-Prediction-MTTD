"""
Cross-cutting summary: combines the static baseline run with all three
horizon logs (5min/1hr/1day) to produce the two comparison plots that
don't belong inside a single mttd_pipeline.run_mttd() call:
  - degradation comparison (adaptive vs never-retrained static baseline)
  - per-horizon comparison (5min / 1hr / 1day side by side)

Run this AFTER experiments/run_5min.py, run_1hr.py, run_1day.py, and a
static baseline run have all completed and written their CSVs to
results/<horizon>/retraining_log.csv.

Usage:
    python evaluation/result_summary.py
"""

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import pandas as pd
import config as cfg

from evaluation.plots import plot_degradation_comparison, plot_horizon_comparison

HORIZONS = ["5min", "1hr", "1day"]


def load_horizon_log(horizon_name):
    path = f"{cfg.RESULTS_DIR}/{horizon_name}/retraining_log.csv"
    if not os.path.exists(path):
        print(f"  [skip] {path} not found — run experiments/run_{horizon_name}.py first.")
        return None
    df = pd.read_csv(path)
    return df[df["cycle"].notna()] if "phase" in df.columns else df


def load_static_baseline_log(horizon_name):
    """
    Expects a JSON file at results/<horizon>/static_baseline_log.json,
    written by a separate static-baseline run (see pipeline/baseline_runner.py).
    Structure: {model_name: [{"day":..., "score":...}, ...]}
    """
    path = f"{cfg.RESULTS_DIR}/{horizon_name}/static_baseline_log.json"
    if not os.path.exists(path):
        print(f"  [skip] {path} not found — no static baseline recorded for {horizon_name}.")
        return None
    with open(path) as f:
        return json.load(f)


def main():
    logs_by_horizon = {}
    for h in HORIZONS:
        df = load_horizon_log(h)
        if df is not None:
            logs_by_horizon[h] = df

    if len(logs_by_horizon) >= 1:
        out_path = f"{cfg.RESULTS_DIR}/summary/horizon_comparison.png"
        plot_horizon_comparison(logs_by_horizon, save_path=out_path)
        print(f"Saved -> {out_path}")

    # Degradation comparison — one plot per horizon that has both an
    # adaptive log AND a static baseline log available.
    for h, adaptive_df in logs_by_horizon.items():
        static_log = load_static_baseline_log(h)
        if static_log is None:
            continue
        out_path = f"{cfg.RESULTS_DIR}/summary/degradation_comparison_{h}.png"
        plot_degradation_comparison(adaptive_df, static_log, save_path=out_path,
                                     title=f"Adaptive vs static degradation ({h})")
        print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
