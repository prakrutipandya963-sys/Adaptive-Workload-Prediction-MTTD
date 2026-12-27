"""
LSTM — searches LSTM_CANDIDATES (6 configs, see config.py) on val_df every
time train() is called, keeping the best-scoring one. Same "dynamically
adjusted each time trained" rationale as RF/SVR — extended here to the
DL models too, so all four pool models get an equal search budget rather
than only RF/SVR (as in the base paper) being tuned.

Target scaling: target is raw-scale (mean ~81k). Feeding that directly
into an MAE-loss network leaves it stuck predicting ~0 (see
feature_prep.py docstring). y_scaler standardizes the target for
training; predict() inverse-transforms back to raw units.

RUNTIME NOTE: this trains 6 full candidate networks per train() call —
i.e. 6x the cost of the old single-config version, on EVERY initial
training and EVERY retrain cycle. Early stopping (patience baked into
each candidate dict) keeps this bounded, but retrains will take
noticeably longer than before. This is the direct cost of "genuinely
fair search," not a bug.
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import config as cfg
from feature_prep import to_sequences, fit_target_scaler, apply_target_scaler, inverse_target_scaler
from evaluation.metrics import performance_score
from models.base_model import BaseModel


def _build(n_features, p):
    model = Sequential([
        LSTM(p["units_1"], return_sequences=True, input_shape=(cfg.SEQ_WINDOW, n_features)),
        Dropout(p["dropout"]),
        LSTM(p["units_2"], return_sequences=False),
        Dropout(p["dropout"]),
        Dense(1),
    ])
    model.compile(optimizer=Adam(learning_rate=p["lr"]), loss="mae")
    return model


class LSTMModel(BaseModel):
    name = "LSTM"

    def __init__(self, n_features):
        self.n_features = n_features
        self.model = None
        self.best_params = None
        self.y_scaler = None

    def train(self, train_df, val_df=None, scaler=None, scale_cols=None, y_scaler=None):
        if y_scaler is None:
            y_scaler = fit_target_scaler(train_df)
        self.y_scaler = y_scaler

        X_tr, y_tr_raw = to_sequences(train_df)
        y_tr = apply_target_scaler(y_tr_raw, self.y_scaler)

        has_val = val_df is not None and len(val_df) > cfg.SEQ_WINDOW
        if has_val:
            X_val, y_val_raw = to_sequences(val_df)
            y_val_scaled = apply_target_scaler(y_val_raw, self.y_scaler)
            candidates = cfg.LSTM_CANDIDATES
        else:
            candidates = cfg.LSTM_CANDIDATES[:1]  # fallback: just the first, no search possible

        best_score, best_model, best_params = None, None, None
        for params in candidates:
            candidate = _build(self.n_features, params)
            callbacks = [
                EarlyStopping(patience=params["early_stop_patience"], restore_best_weights=True),
                ReduceLROnPlateau(factor=0.5, patience=3),
            ]
            val_data = (X_val, y_val_scaled) if has_val else None
            candidate.fit(
                X_tr, y_tr, validation_data=val_data,
                epochs=params["epochs"], batch_size=params["batch_size"],
                callbacks=callbacks, verbose=0,
            )
            if has_val:
                preds_scaled = candidate.predict(X_val, verbose=0).flatten()
                preds = inverse_target_scaler(preds_scaled, self.y_scaler)
                score, _, _ = performance_score(y_val_raw, preds)
            else:
                score = 0.0  # no val_df -> can't score, just take it
            if best_score is None or score < best_score:
                best_score, best_model, best_params = score, candidate, params

        self.model = best_model
        self.best_params = best_params
        if has_val:
            print(f"    [LSTM search] best={best_params} (val_score={best_score:.3f}%)")
        return self

    def predict(self, df, scaler=None, scale_cols=None, y_scaler=None):
        active_y_scaler = y_scaler if y_scaler is not None else self.y_scaler
        if active_y_scaler is None:
            raise ValueError(
                "LSTMModel.predict() has no y_scaler available — "
                "train() must be called (or y_scaler passed explicitly) first."
            )
        X, y_true = to_sequences(df)
        preds_scaled = self.model.predict(X, verbose=0).flatten()
        preds = inverse_target_scaler(preds_scaled, active_y_scaler)
        return y_true, preds
