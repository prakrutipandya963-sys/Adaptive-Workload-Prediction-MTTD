"""
Bi-LSTM — highest-capacity model in the pool (bidirectional doubles
effective units per layer). Processes forward and backward WITHIN the
historical lookback window only (t-SEQ_WINDOW to t) — it never sees
anything at or after the forecast target, so this is not future leakage.
Slightly higher dropout (0.35 vs 0.3) to offset the larger parameter count.

Target scaling: see feature_prep.py docstring / gru_model.py — training
directly on the raw target (mean ~81k) leaves the model stuck predicting
~0. train() requires a y_scaler (fit upstream on the training split only)
to standardize the target before .fit(), and predict() inverse-transforms
the model's output back to real units before returning it.
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Bidirectional, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import config as cfg
from feature_prep import to_sequences, apply_target_scaler, inverse_target_scaler
from models.base_model import BaseModel


class BiLSTMModel(BaseModel):
    name = "BiLSTM"

    def __init__(self, n_features):
        p = cfg.BILSTM_PARAMS
        self.model = Sequential([
            Bidirectional(LSTM(p["units_1"], return_sequences=True),
                           input_shape=(cfg.SEQ_WINDOW, n_features)),
            Dropout(p["dropout"]),
            Bidirectional(LSTM(p["units_2"], return_sequences=False)),
            Dropout(p["dropout"]),
            Dense(1),
        ])
        self.model.compile(optimizer=Adam(learning_rate=p["lr"]), loss="mae")
        self.params = p
        self.y_scaler = None  # set in train(); reused by predict()

    def train(self, train_df, val_df=None, scaler=None, scale_cols=None, y_scaler=None):
        if y_scaler is None:
            raise ValueError(
                "BiLSTMModel.train() requires y_scaler (fit via "
                "feature_prep.fit_target_scaler on the training split) — "
                "training on the raw, unscaled target causes the model to "
                "collapse to near-zero predictions."
            )
        self.y_scaler = y_scaler

        X_tr, y_tr_raw = to_sequences(train_df)
        y_tr = apply_target_scaler(y_tr_raw, self.y_scaler)

        callbacks = [
            EarlyStopping(patience=self.params["early_stop_patience"], restore_best_weights=True),
            ReduceLROnPlateau(factor=0.5, patience=3),
        ]
        val_data = None
        if val_df is not None and len(val_df) > cfg.SEQ_WINDOW:
            X_val, y_val_raw = to_sequences(val_df)
            y_val = apply_target_scaler(y_val_raw, self.y_scaler)
            val_data = (X_val, y_val)

        self.model.fit(
            X_tr, y_tr,
            validation_data=val_data,
            epochs=self.params["epochs"],
            batch_size=self.params["batch_size"],
            callbacks=callbacks,
            verbose=0,
        )
        return self

    def predict(self, df, scaler=None, scale_cols=None, y_scaler=None):
        active_y_scaler = y_scaler if y_scaler is not None else self.y_scaler
        if active_y_scaler is None:
            raise ValueError(
                "BiLSTMModel.predict() has no y_scaler available — "
                "train() must be called (or y_scaler passed explicitly) first."
            )

        X, y_true = to_sequences(df)  # y_true is already raw-unit
        preds_scaled = self.model.predict(X, verbose=0).flatten()
        preds = inverse_target_scaler(preds_scaled, active_y_scaler)
        return y_true, preds
