"""
LightGBM — searches LGBM_CANDIDATES (6 configs, see config.py) on val_df
every time train() is called, keeping the best-scoring one. Same
equal-budget search rationale as RF/SVR/GRU/LSTM.

Included specifically to test whether GRADIENT BOOSTING's sequential
error-correction beats RandomForest's parallel averaging on this
dataset's collinear feature block (8 features >0.90 pairwise
correlation — see Feature_Justification_Report). If LightGBM does not
meaningfully beat RF, that is itself an informative result: it would
suggest RF's edge over GRU/LSTM is a tree-based-methods-in-general
effect on this data, not specific to RF's own averaging mechanism.

Uses to_tabular_windowed() — identical windowed input as RF, so results
are directly comparable model-for-model with no confound from a
different data view.

LightGBM is scale-invariant like RF, so no y_scaler needed for the
target. Accepts a y_scaler kwarg purely for interface consistency;
ignores it, same as RFModel.
"""

from lightgbm import LGBMRegressor
import config as cfg
from feature_prep import to_tabular_windowed
from evaluation.metrics import performance_score
from models.base_model import BaseModel


class LGBMModel(BaseModel):
    name = "LightGBM"

    def __init__(self):
        self.model = None
        self.best_params = None

    def train(self, train_df, val_df=None, scaler=None, scale_cols=None, y_scaler=None):
        X_tr, y_tr = to_tabular_windowed(train_df)

        if val_df is None or len(val_df) <= cfg.SEQ_WINDOW:
            params = cfg.LGBM_CANDIDATES[0]
            self.model = LGBMRegressor(random_state=cfg.RANDOM_SEED, n_jobs=-1, verbose=-1, **params)
            self.model.fit(X_tr, y_tr)
            self.best_params = params
            return self

        X_val, y_val = to_tabular_windowed(val_df)

        best_score, best_model, best_params = None, None, None
        for params in cfg.LGBM_CANDIDATES:
            candidate = LGBMRegressor(random_state=cfg.RANDOM_SEED, n_jobs=-1, verbose=-1, **params)
            candidate.fit(X_tr, y_tr)
            preds = candidate.predict(X_val)
            score, _, _ = performance_score(y_val, preds)
            if best_score is None or score < best_score:
                best_score, best_model, best_params = score, candidate, params

        self.model = best_model
        self.best_params = best_params
        print(f"    [LightGBM search] best={best_params} (val_score={best_score:.3f}%)")
        return self

    def predict(self, df, scaler=None, scale_cols=None, y_scaler=None):
        X, y = to_tabular_windowed(df)
        return y, self.model.predict(X)

    