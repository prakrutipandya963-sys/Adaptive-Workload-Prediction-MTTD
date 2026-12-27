"""
SVR — searches SVR_CANDIDATES (6 configs, see config.py) on val_df every
time train() is called, keeping the best-scoring one. Same "dynamically
adjusted each time trained" rationale as RF (see rf_model.py docstring).

Uses to_tabular_windowed() — same sliding-window input as RF, matching
the base paper's SVR description exactly ("a sliding window of n
minutes, where each record contains the previous n minutes of workloads
and outputs the predicted workload for the next minute").

Target scaling: unlike RF, SVR is NOT scale-invariant — its epsilon-
insensitive loss becomes meaningless at our target's raw ~10^4-10^5
scale. train() fits a y_scaler on the training split and standardizes
the target before fitting each candidate; predict() inverse-transforms
back to raw units.
"""

from sklearn.svm import SVR
import config as cfg
from feature_prep import (
    to_tabular_windowed, fit_target_scaler, apply_target_scaler, inverse_target_scaler,
)
from evaluation.metrics import performance_score
from models.base_model import BaseModel


class SVRModel(BaseModel):
    name = "SVR"

    def __init__(self, n_features=None):
        self.model = None
        self.best_params = None
        self.y_scaler = None

    def train(self, train_df, val_df=None, scaler=None, scale_cols=None, y_scaler=None):
        if y_scaler is None:
            y_scaler = fit_target_scaler(train_df)
        self.y_scaler = y_scaler

        X_tr, y_tr_raw = to_tabular_windowed(train_df)
        y_tr = apply_target_scaler(y_tr_raw, self.y_scaler)

        if val_df is None or len(val_df) <= cfg.SEQ_WINDOW:
            params = cfg.SVR_CANDIDATES[0]
            self.model = SVR(**params)
            self.model.fit(X_tr, y_tr)
            self.best_params = params
            return self

        X_val, y_val_raw = to_tabular_windowed(val_df)

        best_score, best_model, best_params = None, None, None
        for params in cfg.SVR_CANDIDATES:
            candidate = SVR(**params)
            candidate.fit(X_tr, y_tr)
            preds_scaled = candidate.predict(X_val)
            preds = inverse_target_scaler(preds_scaled, self.y_scaler)
            score, _, _ = performance_score(y_val_raw, preds)
            if best_score is None or score < best_score:
                best_score, best_model, best_params = score, candidate, params

        self.model = best_model
        self.best_params = best_params
        print(f"    [SVR search] best={best_params} (val_score={best_score:.3f}%)")
        return self

    def predict(self, df, scaler=None, scale_cols=None, y_scaler=None):
        active_y_scaler = y_scaler if y_scaler is not None else self.y_scaler
        if active_y_scaler is None:
            raise ValueError(
                "SVRModel.predict() has no y_scaler available — "
                "train() must be called (or y_scaler passed explicitly) first."
            )
        X, y_true = to_tabular_windowed(df)
        preds_scaled = self.model.predict(X)
        preds = inverse_target_scaler(preds_scaled, active_y_scaler)
        return y_true, preds
