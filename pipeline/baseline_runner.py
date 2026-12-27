"""
Runs each model ONCE on the initial train window, then applies it across
the full 100-day deployment WITHOUT any retraining. This is the 'static
model' baseline your EDA already characterized (~35% avg degradation,
peaking ~104%) — used only to generate the adaptive-vs-static comparison
plot. Not part of the base paper's Fig.3/4 algorithm itself — this is
MTTD Extended's own contribution-supporting experiment.
"""

from feature_prep import apply_scaler
from evaluation.metrics import performance_score
from pipeline.monitor import get_cycle_data


def run_static_baseline(master_df, trained_pool, deploy_start, deploy_end,
                         scaler, scale_cols, y_scaler):
    """
    trained_pool: the SAME initially-trained models from the bootstrap
    test phase — reused here without ever retraining, for direct
    apples-to-apples comparison against the adaptive run.

    y_scaler: the target scaler fit during that same initial training
    call (pipeline.trainer.train_pool). Since this baseline never
    retrains, this one scaler is reused for every cycle across the full
    100-day window — GRU/LSTM/SVR need it to inverse-transform their
    output back to raw units before scoring; RF ignores it.

    Returns: {model_name: [{"cycle":..., "day":..., "score":..., "rmse":..., "mae":...}, ...]}
    """
    log = {name: [] for name in trained_pool}
    current_day = deploy_start
    cycle_idx = 0

    while current_day < deploy_end:
        cycle_idx += 1
        cycle_raw = get_cycle_data(master_df, current_day)
        if len(cycle_raw) == 0:
            break
        cycle_df = apply_scaler(cycle_raw, scaler, scale_cols)

        for name, model in trained_pool.items():
            y_true, y_pred = model.predict(cycle_df, y_scaler=y_scaler)
            score, r, m = performance_score(y_true, y_pred)
            log[name].append({"cycle": cycle_idx, "day": current_day,
                               "score": score, "rmse": r, "mae": m})

        current_day += 1

    return log
