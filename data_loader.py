"""
Loads the pre-split processed CSVs (produced by preprocessing/make_splits.py)
and applies horizon-specific target shifting at experiment time.

Design notes (see chat history for full rationale):
- The day-based 28/7/100 split is horizon-independent and materialized once
  by preprocessing/make_splits.py into DATA/processed/.
- Horizon target shifting (5min/1hr/1day) is applied dynamically here, since
  it changes per experiment while the underlying day split does not.
- Sliding-window retraining needs to slice arbitrary day ranges that can span
  the original train/test/deploy boundaries, so load_master_timeline()
  reconstitutes one continuous, day-indexed timeline.
"""

import pandas as pd
import numpy as np
import config as cfg


def load_processed():
    train_df = pd.read_csv(f"{cfg.PROCESSED_DIR}/train.csv", parse_dates=["timestamp_utc"])
    test_df = pd.read_csv(f"{cfg.PROCESSED_DIR}/bootstrap_test.csv", parse_dates=["timestamp_utc"])
    deploy_df = pd.read_csv(f"{cfg.PROCESSED_DIR}/deployment.csv", parse_dates=["timestamp_utc"])
    return train_df, test_df, deploy_df


def load_master_timeline():
    """Concatenates all three processed splits back into one continuous,
    day-indexed timeline — needed for sliding-window retraining, which
    must be able to pull day ranges spanning the original train/test/
    deploy boundaries."""
    train_df, test_df, deploy_df = load_processed()
    master = pd.concat([train_df, test_df, deploy_df], ignore_index=True)
    assert master["day_index"].is_monotonic_increasing, "Processed splits are out of order."
    return master


def add_horizon_target(df, horizon_steps, target_col=cfg.TARGET_COL):
    """
    Shifts target backward by horizon_steps so row i's label is the
    workload horizon_steps ahead of row i. Drops the trailing rows that
    no longer have a valid future target.
    """
    df = df.copy()
    df["target"] = df[target_col].shift(-horizon_steps)
    df = df.iloc[:-horizon_steps] if horizon_steps > 0 else df
    return df.reset_index(drop=True)


def slice_days(df, start_day, end_day):
    """Inclusive of start_day, exclusive of end_day. Day-index based slicing."""
    mask = (df["day_index"] >= start_day) & (df["day_index"] < end_day)
    return df.loc[mask].reset_index(drop=True)
