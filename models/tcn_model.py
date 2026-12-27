"""
TCN (Temporal Convolutional Network) — stacked dilated causal Conv1D
residual blocks. Searches TCN_CANDIDATES (6 configs, see config.py) on
val_df every time train() is called, same equal-budget pattern as the
rest of the pool.

RATIONALE: included specifically to test whether the recurrence-based
models (GRU/LSTM) are underperforming RF/SVR because of an architectural
mismatch, not because DL is a bad fit for this problem. A recurrent
model has to propagate signal through SEQ_WINDOW=30 sequential steps to
reach the earliest lookback step; a TCN with dilated convolutions
reaches the same distance with a much shorter path length (O(log n)
layers vs O(n) recurrent steps), which should make it more efficient at
exploiting long-range structure within the window (e.g. the cyclical
pattern behind requests_lag_12/lag_288's correlation decay) than plain
recurrence currently manages.

No external tcn library — built from tf.keras.layers.Conv1D directly
(causal padding + dilation_rate) to avoid a new dependency, since
everything else in this pool is pure tensorflow.keras already.

Target scaling: identical rationale/approach to GRU/LSTM (raw target
~81k mean breaks MAE-loss training without scaling) — y_scaler
standardizes for training, predict() inverse-transforms back to raw
units.

Uses to_sequences() — the same SEQ_WINDOW=30 lookback as GRU/LSTM/
Attention-LSTM, so all sequence-based models see identical input shape
and are directly comparable model-for-model.
"""

from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Conv1D, Dropout, Add, GlobalAveragePooling1D, Dense
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import config as cfg
from feature_prep import to_sequences, fit_target_scaler, apply_target_scaler, inverse_target_scaler
from evaluation.metrics import performance_score
from models.base_model import BaseModel


def _residual_block(x, filters, kernel_size, dilation_rate, dropout):
    prev = x
    h = Conv1D(filters, kernel_size, padding="causal",
               dilation_rate=dilation_rate, activation="relu")(x)
    h = Dropout(dropout)(h)
    h = Conv1D(filters, kernel_size, padding="causal",
               dilation_rate=dilation_rate, activation="relu")(h)
    h = Dropout(dropout)(h)
    # 1x1 conv to match channel count for the residual add, only when needed
    if prev.shape[-1] != filters:
        prev = Conv1D(filters, 1, padding="same")(prev)
    return Add()([prev, h])


def _build(n_features, p):
    inputs = Input(shape=(cfg.SEQ_WINDOW, n_features))
    x = inputs
    for i in range(p["num_blocks"]):
        dilation = 2 ** i  # 1, 2, 4, 8... -> exponentially growing receptive field
        x = _residual_block(x, p["filters"], p["kernel_size"], dilation, p["dropout"])
    x = GlobalAveragePooling1D()(x)
    outputs = Dense(1)(x)
    model = Model(inputs, outputs)
    model.compile(optimizer=Adam(learning_rate=p["lr"]), loss="mae")
    return model


class TCNModel(BaseModel):
    name = "TCN"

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
            candidates = cfg.TCN_CANDIDATES
        else:
            candidates = cfg.TCN_CANDIDATES[:1]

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
                score = 0.0
            if best_score is None or score < best_score:
                best_score, best_model, best_params = score, candidate, params

        self.model = best_model
        self.best_params = best_params
        if has_val:
            print(f"    [TCN search] best={best_params} (val_score={best_score:.3f}%)")
        return self

    def predict(self, df, scaler=None, scale_cols=None, y_scaler=None):
        active_y_scaler = y_scaler if y_scaler is not None else self.y_scaler
        if active_y_scaler is None:
            raise ValueError(
                "TCNModel.predict() has no y_scaler available — "
                "train() must be called (or y_scaler passed explicitly) first."
            )
        X, y_true = to_sequences(df)
        preds_scaled = self.model.predict(X, verbose=0).flatten()
        preds = inverse_target_scaler(preds_scaled, active_y_scaler)
        return y_true, preds