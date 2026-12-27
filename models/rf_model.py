"""
Random Forest — searches RF_CANDIDATES (6 configs, see config.py) on
val_df every time train() is called, keeping the best-scoring one. This
matches the base paper's own description: "parameters are selected
dynamically, adjusted each time an algorithm is trained... using grid
search" — applied here at every initial training AND every retrain
cycle, not as a one-off offline step.

Uses to_tabular_windowed() (same SEQ_WINDOW=30 lookback GRU/LSTM get via
to_sequences, flattened into columns) — matches the base paper's "as
with SVM, the dataset must be converted into a tabular form" description
for RF, and keeps RF aligned to the exact same rows as every other model.

RF is scale-invariant, so no y_scaler needed for the target — it trains
and predicts on raw units directly. It still accepts a y_scaler kwarg
purely for interface consistency with the other models; RF ignores it.
"""

from sklearn.ensemble import RandomForestRegressor
import config as cfg
from feature_prep import to_tabular_windowed
from evaluation.metrics import performance_score
from models.base_model import BaseModel


class RFModel(BaseModel):
    name = "RandomForest"

    def __init__(self):
        self.model = None
        self.best_params = None

    def train(self, train_df, val_df=None, scaler=None, scale_cols=None, y_scaler=None):
        X_tr, y_tr = to_tabular_windowed(train_df)

        if val_df is None or len(val_df) <= cfg.SEQ_WINDOW:
            # Fallback: no val_df available (shouldn't happen in normal
            # pipeline flow — trainer.py always passes one) -> use the
            # first candidate as a safe default rather than erroring out.
            params = cfg.RF_CANDIDATES[0]
            self.model = RandomForestRegressor(random_state=cfg.RANDOM_SEED, n_jobs=-1, **params)
            self.model.fit(X_tr, y_tr)
            self.best_params = params
            return self

        X_val, y_val = to_tabular_windowed(val_df)

        best_score, best_model, best_params = None, None, None
        for params in cfg.RF_CANDIDATES:
            candidate = RandomForestRegressor(random_state=cfg.RANDOM_SEED, n_jobs=-1, **params)
            candidate.fit(X_tr, y_tr)
            preds = candidate.predict(X_val)
            score, _, _ = performance_score(y_val, preds)
            if best_score is None or score < best_score:
                best_score, best_model, best_params = score, candidate, params

        self.model = best_model
        self.best_params = best_params
        print(f"    [RF search] best={best_params} (val_score={best_score:.3f}%)")
        return self

    def predict(self, df, scaler=None, scale_cols=None, y_scaler=None):
        X, y = to_tabular_windowed(df)
        return y, self.model.predict(X)
