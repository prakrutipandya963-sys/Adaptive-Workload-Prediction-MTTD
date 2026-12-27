"""
Top-level MTTD orchestrator — wires monitor/trainer/tester/deployer/
model_selector/threshold_manager together, matching the base paper's
Fig.3 (algorithmic workflow) and Fig.4 (flowchart) exactly. Only the
model pool differs (RF/GRU/LSTM/SVR instead of ARIMA/RF/SVR) — see
pipeline/trainer.py:build_model_pool(). This function itself is pool-
agnostic (just calls build_model_pool/train_pool generically), so no
other change was needed here for the BiLSTM -> SVR swap.

Writes, per horizon, into results/<horizon_name>/:
  - retraining_log.csv   (score/threshold/status per deployment cycle)
  - predictions.csv      (y_true/y_pred per cycle, per active model)
  - switches.csv         (every retrain-triggered model change)
  - threshold_log.csv    (threshold value per cycle, extracted from retraining_log)
  - figures/*.png        (test predictions, score trend, switching timeline,
                           before/after retrain comparison)

Threshold: selected with MTTD_THRESHOLD_VARIANT = paper | rolling | mad.
For "rolling" and "mad" the threshold history is seeded from the active
model's per-day test-window scores (no paper-threshold fallback).
"""

import os
import json
import pandas as pd

import config as cfg
from utils import set_global_seed
from data_loader import load_master_timeline, add_horizon_target, slice_days
from feature_prep import fit_scaler, apply_scaler
from pipeline.trainer import build_model_pool, train_pool
from pipeline.tester import test_pool, daily_test_scores
from pipeline.model_selector import select_best
from pipeline.threshold_manager import ThresholdManager
from pipeline.deployer import run_deployment
from pipeline.baseline_runner import run_static_baseline

from evaluation.plots import (
    plot_predictions_vs_actual, plot_score_trend, plot_switching_timeline,
    plot_before_after_retrain,
)


def run_mttd(horizon_steps, horizon_name, run_static_baseline_too=True):
    set_global_seed()
    print(f"\n=== MTTD run | horizon = {horizon_name} ({horizon_steps} steps) | "
          f"feature_variant = {cfg.FEATURE_VARIANT} ({len(cfg.FEATURE_COLS)} features) | "
          f"threshold = {cfg.THRESHOLD_VARIANT} ===\n")

    # ---------- Load full timeline ----------
    master_df = load_master_timeline()
    master_df = add_horizon_target(master_df, horizon_steps)
    n_features = len(cfg.FEATURE_COLS)
    total_days = int(master_df["day_index"].max()) + 1
    print(f"Master timeline: {total_days} days, {len(master_df)} rows\n")

    # ---------- Initial split (days 0-27 train, 28-34 test, 35-134 deploy) ----------
    train_start, train_end = 0, cfg.TRAIN_DAYS
    test_start, test_end = cfg.TRAIN_DAYS, cfg.TRAIN_DAYS + cfg.TEST_DAYS
    deploy_start, deploy_end = test_end, test_end + cfg.DEPLOY_DAYS

    train_raw = slice_days(master_df, train_start, train_end)
    scaler, scale_cols = fit_scaler(train_raw)

    n_val = cfg.VAL_DAYS * cfg.STEPS_PER_DAY
    fit_raw = train_raw.iloc[:-n_val].reset_index(drop=True)
    val_raw = train_raw.iloc[-n_val:].reset_index(drop=True)
    fit_df = apply_scaler(fit_raw, scaler, scale_cols)
    val_df = apply_scaler(val_raw, scaler, scale_cols)

    test_raw = slice_days(master_df, test_start, test_end)
    test_df = apply_scaler(test_raw, scaler, scale_cols)

    print(f"Initial window -> fit={len(fit_df)} val={len(val_df)} test={len(test_df)} rows\n")

    # ---------- Phase 2-3: initial training + testing ----------
    print("Phase 2-3: training and testing initial model pool...")
    pool = build_model_pool(n_features)
    pool, y_scaler = train_pool(pool, fit_df, val_df)
    results = test_pool(pool, test_df, y_scaler=y_scaler)
    active_name, active_info = select_best(results)
    print(f"\n-> Active model selected: {active_name} "
          f"(test score={active_info['score']:.3f}%)\n")

    # Keep a copy of the initially-trained pool for the static baseline run
    initial_pool = pool
    initial_scaler, initial_scale_cols = scaler, scale_cols
    initial_y_scaler = y_scaler

    # Per-day scores of the selected model on the held-out test window.
    # Seeds the threshold history for "rolling" / "mad" (no paper fallback).
    test_daily_scores = daily_test_scores(
        pool[active_name], master_df, test_start, test_end,
        scaler, scale_cols, y_scaler,
    )
    print(f"Seeding threshold history with {len(test_daily_scores)} test-window "
          f"daily scores: {[round(s, 3) for s in test_daily_scores]}")

    threshold_mgr = ThresholdManager()
    threshold_mgr.init_from_test_score(
        active_info["score"], daily_scores=test_daily_scores
    )

    # ---------- Phase 4: continuous deployment ----------
    print("Phase 4: continuous deployment...\n")
    (log, predictions_log, switches_log,
     pool, active_name, scaler, scale_cols, y_scaler) = run_deployment(
        master_df, pool, active_name, deploy_start, deploy_end,
        scaler, scale_cols, threshold_mgr, n_features, y_scaler,
    )

    out_dir = f"{cfg.RESULTS_DIR}/{horizon_name}"
    fig_dir = f"{out_dir}/figures"
    os.makedirs(fig_dir, exist_ok=True)

    # ---------- Save CSVs ----------
    log_df = pd.DataFrame(log)
    log_df.to_csv(f"{out_dir}/retraining_log.csv", index=False)

    # predictions.csv — y_true/y_pred stored as JSON strings per row (variable length)
    preds_df = pd.DataFrame(predictions_log)
    if not preds_df.empty:
        preds_df["y_true"] = preds_df["y_true"].apply(json.dumps)
        preds_df["y_pred"] = preds_df["y_pred"].apply(json.dumps)
    preds_df.to_csv(f"{out_dir}/predictions.csv", index=False)

    switches_df = pd.DataFrame(switches_log)
    switches_df.to_csv(f"{out_dir}/switches.csv", index=False)

    # threshold_log.csv — thin extraction of threshold-relevant columns
    # (baseline / spread / implied_margin / n_hist are the adaptive-threshold
    # diagnostics; for the paper variant baseline = previous score, spread empty)
    threshold_cols = [
        c for c in [
            "cycle", "day", "active_model", "score", "threshold", "status",
            "retrained", "baseline", "spread", "implied_margin", "n_hist",
        ] if c in log_df.columns
    ]
    log_df[threshold_cols].to_csv(f"{out_dir}/threshold_log.csv", index=False)

    print(f"\nSaved CSVs -> {out_dir}/ "
          f"(retraining_log.csv, predictions.csv, switches.csv, threshold_log.csv)")

    # ---------- Figures ----------
    # NOTE: uses initial_y_scaler (not the possibly-retrained `y_scaler`
    # returned above) because `results`/test_df here are from the INITIAL
    # training/testing phase, not the final retrained pool.
    y_pred_dict = {name: r["model"].predict(test_df, y_scaler=initial_y_scaler)[1]
                   for name, r in results.items()}
    y_true_test = list(results.values())[0]["model"].predict(test_df, y_scaler=initial_y_scaler)[0]
    plot_predictions_vs_actual(
        y_true_test, y_pred_dict,
        title=f"Test phase — predicted vs real ({horizon_name})",
        save_path=f"{fig_dir}/test_predictions.png",
    )

    plot_score_trend(log_df, save_path=f"{fig_dir}/score_trend.png",
                      title=f"Score trend across deployment ({horizon_name})")

    plot_switching_timeline(log_df, save_path=f"{fig_dir}/switching_timeline.png",
                             title=f"Active model over time ({horizon_name})")

    if not switches_df.empty:
        plot_before_after_retrain(switches_df, log_df,
                                   save_path=f"{fig_dir}/before_after_retrain.png")

    print(f"Saved figures -> {fig_dir}/")

    # ---------- Optional: static (never-retrained) baseline for degradation comparison ----------
    if run_static_baseline_too:
        print("\nRunning static (never-retrained) baseline for degradation comparison...")
        static_log = run_static_baseline(
            master_df, initial_pool, deploy_start, deploy_end,
            initial_scaler, initial_scale_cols, initial_y_scaler,
        )
        with open(f"{out_dir}/static_baseline_log.json", "w") as f:
            json.dump(static_log, f)
        print(f"Saved -> {out_dir}/static_baseline_log.json")

    return log_df


if __name__ == "__main__":
    run_mttd(horizon_steps=cfg.HORIZON_STEPS, horizon_name=cfg.HORIZON_NAME)