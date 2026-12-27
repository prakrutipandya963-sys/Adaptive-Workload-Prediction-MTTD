"""Phase 3 (Testing) — evaluate each trained model on a held-out set, compute Score (Eq.4)."""

from evaluation.metrics import performance_score
from feature_prep import apply_scaler
from pipeline.monitor import get_cycle_data


def test_pool(pool, test_df, y_scaler=None):
    """
    y_scaler is the target scaler fit during this training/retrain cycle
    (returned by pipeline.trainer.train_pool). Passed through to every
    model's predict() so GRU/LSTM/BiLSTM inverse-transform their output
    back to raw units before scoring — RF ignores it and predicts raw
    values directly either way, so scores stay comparable across the pool.
    """
    results = {}
    for name, model in pool.items():
        y_true, y_pred = model.predict(test_df, y_scaler=y_scaler)
        score, r, m = performance_score(y_true, y_pred)
        results[name] = {"score": score, "rmse": r, "mae": m, "model": model}
        print(f"  [{name}] score={score:.3f}%  rmse={r:.3f}  mae={m:.3f}")
    return results


def daily_test_scores(model, master_df, start_day, end_day,
                      scaler, scale_cols, y_scaler=None):
    """
    Per-day scores of `model` on days [start_day, end_day), computed exactly
    like a deployment cycle (one day of data -> predict -> performance_score).

    Used to seed the adaptive threshold history ("rolling" / "mad" variants)
    with the model's held-out test-window behaviour, so the threshold is
    defined from the first deployment day and no paper-threshold fallback is
    needed. `scaler`, `scale_cols` and `y_scaler` must be the ones fitted for
    the SAME training window that produced `model`.
    """
    scores = []
    for day in range(start_day, end_day):
        raw = get_cycle_data(master_df, day)
        if len(raw) == 0:
            continue
        df = apply_scaler(raw, scaler, scale_cols)
        y_true, y_pred = model.predict(df, y_scaler=y_scaler)
        score, _, _ = performance_score(y_true, y_pred)
        scores.append(float(score))
    return scores