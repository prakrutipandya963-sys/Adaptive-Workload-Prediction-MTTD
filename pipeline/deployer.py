"""
Phase 4 (Continuous Deployment) — the main loop: predict each cycle,
score it, check the retraining threshold, and retrain on a sliding
28-day window when two successive breaches occur.

Logs three separate streams, matching the results/ folder layout:
  - `log`             -> retraining_log.csv (score/threshold/status per cycle)
  - `predictions_log` -> predictions.csv (y_true/y_pred per cycle, per model)
  - `switches_log`    -> switches.csv (every retrain-triggered model change)

Threshold seeding: for the adaptive threshold variants ("rolling", "mad")
the threshold history is re-seeded after every retraining with the NEW
model's per-day scores on its test window (no paper-threshold fallback).
"""

import config as cfg
from data_loader import slice_days
from feature_prep import fit_scaler, apply_scaler
from evaluation.metrics import performance_score
from pipeline.monitor import get_cycle_data
from pipeline.trainer import build_model_pool, train_pool
from pipeline.tester import test_pool, daily_test_scores
from pipeline.model_selector import select_best


def run_deployment(master_df, pool, active_name, deploy_start, deploy_end,
                    scaler, scale_cols, threshold_mgr, n_features, y_scaler):
    log = []
    predictions_log = []
    switches_log = []

    current_day = deploy_start
    cycle_idx = 0

    while current_day < deploy_end:
        cycle_idx += 1
        cycle_raw = get_cycle_data(master_df, current_day)
        if len(cycle_raw) == 0:
            break
        cycle_df = apply_scaler(cycle_raw, scaler, scale_cols)

        active_model = pool[active_name]
        y_true, y_pred = active_model.predict(cycle_df, y_scaler=y_scaler)
        score, r, m = performance_score(y_true, y_pred)

        predictions_log.append({
            "cycle": cycle_idx, "day": current_day, "active_model": active_name,
            "y_true": y_true.tolist(), "y_pred": y_pred.tolist(),
        })

        status, threshold = threshold_mgr.evaluate(score)
        print(f"Cycle {cycle_idx} (day {current_day}): active={active_name} "
              f"score={score:.3f}% threshold={threshold:.3f}% status={status}")

        row = {"cycle": cycle_idx, "day": current_day, "active_model": active_name,
               "score": score, "rmse": r, "mae": m, "threshold": threshold,
               "status": status, "retrained": False}

        # Baseline / spread / implied margin / history size of the threshold
        # used in THIS cycle. Must be read before reset() below.
        row.update(threshold_mgr.last_log_fields())

        if status == "retrain_trigger":
            print(f"  -> two successive breaches: retraining on sliding "
                  f"28-day window ending day {current_day}.\n")

            # ---- Sliding window: most recent 28 (train) + 7 (test) days
            # ---- immediately preceding "now" ----
            new_train_start = max(0, current_day - cfg.TRAIN_DAYS - cfg.TEST_DAYS)
            new_train_end = max(new_train_start + cfg.TRAIN_DAYS, current_day - cfg.TEST_DAYS)
            new_test_start = new_train_end
            new_test_end = current_day

            # Scaler refit on the NEW window — drift affects feature
            # distributions too, not just the target, so a fixed scaler
            # from day 0 would itself go stale.
            new_train_raw = slice_days(master_df, new_train_start, new_train_end)
            scaler, scale_cols = fit_scaler(new_train_raw)

            n_val = cfg.VAL_DAYS * cfg.STEPS_PER_DAY
            fit_raw = new_train_raw.iloc[:-n_val].reset_index(drop=True)
            val_raw = new_train_raw.iloc[-n_val:].reset_index(drop=True)
            fit_df = apply_scaler(fit_raw, scaler, scale_cols)
            val_df = apply_scaler(val_raw, scaler, scale_cols)

            test_raw = slice_days(master_df, new_test_start, new_test_end)
            test_df = apply_scaler(test_raw, scaler, scale_cols)

            old_active_name = active_name

            pool = build_model_pool(n_features)
            # train_pool refits the target scaler on THIS new fit window too
            # (drift affects the target's distribution, not just features) —
            # replaces the outer y_scaler for all subsequent cycles.
            pool, y_scaler = train_pool(pool, fit_df, val_df)
            results = test_pool(pool, test_df, y_scaler=y_scaler)
            active_name, active_info = select_best(results)

            # Re-seed the threshold from the NEW model's per-day scores on its
            # test window (same scaler / y_scaler as the new training window).
            new_daily_scores = daily_test_scores(
                pool[active_name], master_df, new_test_start, new_test_end,
                scaler, scale_cols, y_scaler,
            )
            threshold_mgr.reset(active_info["score"], daily_scores=new_daily_scores)
            row["retrained"] = True
            row["new_active_model"] = active_name
            row["retrain_window_days"] = f"{new_train_start}-{new_train_end}"

            switches_log.append({
                "day": current_day, "cycle": cycle_idx,
                "from_model": old_active_name, "to_model": active_name,
                "score_before": score, "score_after_retest": active_info["score"],
                "reason": "two_successive_breaches",
                "retrain_window_days": f"{new_train_start}-{new_train_end}",
            })

            print(f"  -> new active model: {active_name} "
                  f"(re-test score={active_info['score']:.3f}%)\n")

        log.append(row)
        current_day += 1

    return log, predictions_log, switches_log, pool, active_name, scaler, scale_cols, y_scaler