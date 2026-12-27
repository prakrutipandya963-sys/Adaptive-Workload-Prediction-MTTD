"""
Attention-LSTM — an LSTM encoder followed by self-attention
(MultiHeadAttention over the LSTM's own output sequence), residual-added
and pooled. Searches ATTLSTM_CANDIDATES (6 configs, see config.py) on
val_df every time train() is called, same equal-budget pattern as the
rest of the pool.

RATIONALE: this is the framework's "Transformer-based predictor"
extension named in the base paper's Future Work section, scoped
proportionately to SEQ_WINDOW=30. A full Informer (ProbSparse attention)
or PatchTST (patch tokenization + channel independence) are both
architecturally built for much longer lookback windows and/or
multi-output forecasting than this framework uses — see dissertation
methodology notes. This design instead adds self-attention ON TOP OF an
LSTM: the LSTM still encodes local sequential structure, while
multi-head self-attention lets the model learn EXPLICITLY which of the
30 past steps matter most for a given horizon (e.g. weighting the step
matching yesterday's same time more heavily), rather than relying on the
LSTM's hidden state to implicitly compress that automatically.

Target scaling / to_sequences(): identical rationale and usage to
GRU/LSTM/TCN.
"""

from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, LSTM, Dropout, MultiHeadAttention, Add,
    LayerNormalization, GlobalAveragePooling1D, Dense
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import config as cfg
from feature_prep import to_sequences, fit_target_scaler, apply_target_scaler, inverse_target_scaler
from evaluation.metrics import performance_score
from models.base_model import BaseModel


def _build(n_features, p):
    inputs = Input(shape=(cfg.SEQ_WINDOW, n_features))
    x = LSTM(p["lstm_units"], return_sequences=True)(inputs)
    x = Dropout(p["dropout"])(x)

    attn_out = MultiHeadAttention(
        num_heads=p["num_heads"], key_dim=p["key_dim"]
    )(query=x, value=x, key=x)  # self-attention: LSTM output attends to itself
    x = Add()([x, attn_out])     # residual connection around attention
    x = LayerNormalization()(x)

    x = GlobalAveragePooling1D()(x)
    x = Dense(p["dense_units"], activation="relu")(x)
    x = Dropout(p["dropout"])(x)
    outputs = Dense(1)(x)

    model = Model(inputs, outputs)
    model.compile(optimizer=Adam(learning_rate=p["lr"]), loss="mae")
    return model


class AttentionLSTMModel(BaseModel):
    name = "AttentionLSTM"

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
            candidates = cfg.ATTLSTM_CANDIDATES
        else:
            candidates = cfg.ATTLSTM_CANDIDATES[:1]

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
            print(f"    [AttentionLSTM search] best={best_params} (val_score={best_score:.3f}%)")
        return self

    def predict(self, df, scaler=None, scale_cols=None, y_scaler=None):
        active_y_scaler = y_scaler if y_scaler is not None else self.y_scaler
        if active_y_scaler is None:
            raise ValueError(
                "AttentionLSTMModel.predict() has no y_scaler available — "
                "train() must be called (or y_scaler passed explicitly) first."
            )
        X, y_true = to_sequences(df)
        preds_scaled = self.model.predict(X, verbose=0).flatten()
        preds = inverse_target_scaler(preds_scaled, active_y_scaler)
        return y_true, preds

    