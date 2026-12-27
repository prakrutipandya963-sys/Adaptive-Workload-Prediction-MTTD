"""
xgboost_model.py

XGBoost — searches cfg.XGB_CANDIDATES (6 configs, add to config.py — see
suggested template in config_additions_template.py) on val_df every time
train() is called, keeping the best-scoring one. Same equal-budget search
rationale as RF/LightGBM/SVR/GRU/LSTM.

Included alongside LightGBM (not instead of it) specifically to test
whether XGBoost's regularized, level-wise-by-default boosting behaves
differently from LightGBM's leaf-wise boosting on this dataset's
collinear feature block (8 features >0.90 pairwise correlation — see
Feature_Justification_Report). If XGBoost and LightGBM converge to near-
identical val_score, that is itself an informative result: it would
suggest the "gradient boosting" family effect is what matters on this
data, not the specific leaf-wise-vs-level-wise growth strategy.

Uses to_tabular_windowed() — identical windowed input as RF/LightGBM, so
results are directly comparable model-for-model with no confound from a
different data view.

XGBoost is scale-invariant like RF/LightGBM, so no y_scaler is needed for
the target. Accepts a y_scaler kwarg purely for interface consistency;
ignores it, same as RFModel/LGBMModel.

ASSUMPTIONS FLAGGED FOR INTEGRATION (please check/adjust):
  1. cfg.XGB_CANDIDATES: a NEW list of 6 equal-budget hyperparameter
     dicts is expected in config.py — see config_additions_template.py
     for a suggested starting list (mirrors the kind of knobs LGBM_
     CANDIDATES likely varies: n_estimators, max_depth, learning_rate).
  2. `xgboost` is not yet in requirements.txt — add `xgboost` (installs
     the scikit-learn-compatible XGBRegressor used below).
  3. Uses XGBRegressor's sklearn-compatible API (fit/predict), matching
     how LGBMRegressor/SVR are used elsewhere in this pool — no native
     xgb.Booster / DMatrix code path, to keep this file a drop-in
     structural twin of lightgbm_model.py.
"""

from xgboost import XGBRegressor
import config as cfg
from feature_prep import to_tabular_windowed
from evaluation.metrics import performance_score
from models.base_model import BaseModel


class XGBoostModel(BaseModel):
    name = "XGBoost"

    def __init__(self):
        self.model = None
        self.best_params = None

    def train(self, train_df, val_df=None, scaler=None, scale_cols=None, y_scaler=None):
        X_tr, y_tr = to_tabular_windowed(train_df)

        if val_df is None or len(val_df) <= cfg.SEQ_WINDOW:
            params = cfg.XGB_CANDIDATES[0]
            self.model = XGBRegressor(
                random_state=cfg.RANDOM_SEED, n_jobs=-1, verbosity=0, **params
            )
            self.model.fit(X_tr, y_tr)
            self.best_params = params
            return self

        X_val, y_val = to_tabular_windowed(val_df)

        best_score, best_model, best_params = None, None, None
        for params in cfg.XGB_CANDIDATES:
            candidate = XGBRegressor(
                random_state=cfg.RANDOM_SEED, n_jobs=-1, verbosity=0, **params
            )
            candidate.fit(X_tr, y_tr)
            preds = candidate.predict(X_val)
            score, _, _ = performance_score(y_val, preds)
            if best_score is None or score < best_score:
                best_score, best_model, best_params = score, candidate, params

        self.model = best_model
        self.best_params = best_params
        print(f"    [XGBoost search] best={best_params} (val_score={best_score:.3f}%)")
        return self

    def predict(self, df, scaler=None, scale_cols=None, y_scaler=None):
        X, y = to_tabular_windowed(df)
        return y, self.model.predict(X)