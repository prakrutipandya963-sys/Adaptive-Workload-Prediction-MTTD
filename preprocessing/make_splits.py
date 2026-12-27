"""
One-time split generator: reads the clean feature CSV, adds day_index,
and writes train/bootstrap_test/deployment CSVs to DATA/processed/.
Run this once (or whenever DATA/raw changes) before any experiment:

    python preprocessing/make_splits.py

'bootstrap_test' naming = the initial 7-day held-out test used to
bootstrap the first active-model selection (Phase 2-3), distinct from
the deployment-phase sliding retrain windows (which slice their own
train/test pairs directly from the master timeline at retrain time).

NOTE: horizon target shifting is NOT applied here — it stays dynamic
in data_loader.add_horizon_target() since it changes per experiment
(5min/1hr/1day), while this day-based split is horizon-independent.
"""

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import config as cfg


def main():
    df = pd.read_csv(cfg.RAW_DATA_PATH)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"])
    df = df.sort_values("timestamp_utc").reset_index(drop=True)
    df["day_index"] = np.arange(len(df)) // cfg.STEPS_PER_DAY

    n_train = cfg.TRAIN_DAYS * cfg.STEPS_PER_DAY
    n_test = cfg.TEST_DAYS * cfg.STEPS_PER_DAY
    n_deploy = cfg.DEPLOY_DAYS * cfg.STEPS_PER_DAY

    train_df = df.iloc[:n_train].reset_index(drop=True)
    test_df = df.iloc[n_train:n_train + n_test].reset_index(drop=True)
    deploy_df = df.iloc[n_train + n_test: n_train + n_test + n_deploy].reset_index(drop=True)

    os.makedirs(cfg.PROCESSED_DIR, exist_ok=True)
    train_df.to_csv(f"{cfg.PROCESSED_DIR}/train.csv", index=False)
    test_df.to_csv(f"{cfg.PROCESSED_DIR}/bootstrap_test.csv", index=False)
    deploy_df.to_csv(f"{cfg.PROCESSED_DIR}/deployment.csv", index=False)

    print(f"train.csv          -> {len(train_df)} rows "
          f"(days 0-{cfg.TRAIN_DAYS - 1})")
    print(f"bootstrap_test.csv -> {len(test_df)} rows "
          f"(days {cfg.TRAIN_DAYS}-{cfg.TRAIN_DAYS + cfg.TEST_DAYS - 1})")
    print(f"deployment.csv     -> {len(deploy_df)} rows "
          f"(days {cfg.TRAIN_DAYS + cfg.TEST_DAYS}-"
          f"{cfg.TRAIN_DAYS + cfg.TEST_DAYS + cfg.DEPLOY_DAYS - 1})")

    total_expected = n_train + n_test + n_deploy
    if len(df) < total_expected:
        print(f"\nWARNING: raw data has {len(df)} rows but split expects "
              f"{total_expected} rows (135 days x 288). Deployment set may "
              f"be truncated — check DATA/raw/{os.path.basename(cfg.RAW_DATA_PATH)}.")


if __name__ == "__main__":
    main()
