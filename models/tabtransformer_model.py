"""
Tabular Transformer (FT-Transformer-style) -- feature-tokenizer plus
self-attention over the tabular windowed view (see config.py's
TABTRANSFORMER_CANDIDATES), following Gorishniy, Rubachev, Khrulkov &
Babenko (2021), "Revisiting Deep Learning Models for Tabular Data"
(NeurIPS 34). Like Attention-LSTM, this is the framework's attention-
based extension named in the base paper's Future Work section, but
applied to the tabular/windowed representation (same view as RF/SVR/
LightGBM/XGBoost, via to_tabular_windowed()) rather than the temporal-
sequence view GRU/LSTM/TCN/Attention-LSTM use via to_sequences().

Searches TABTRANSFORMER_CANDIDATES (6 configs, see config.py) on val_df
every time train() is called, keeping the best-scoring one -- same
equal-budget search rationale as every other pool member. Each
candidate dict follows the exact same convention as GRU_CANDIDATES /
LSTM_CANDIDATES / TCN_CANDIDATES / ATTLSTM_CANDIDATES: lr, batch_size,
epochs, and early_stop_patience live INSIDE each candidate dict (not as
constructor args), so every candidate gets its own full training run
with its own early-stopping budget.

Like SVR, this is a gradient-trained neural network, so the target is
NOT scale-invariant: train() fits a y_scaler on the training split (or
reuses one passed in) and standardizes the target before fitting each
candidate; predict() inverse-transforms back to raw request-count
units.

TOKENIZATION DESIGN (confirmed against feature_prep.py):
    to_tabular_windowed() builds X via to_sequences() -- an array of
    shape (n_samples, window, n_features) where feats[i-window:i, :] is
    the window slice -- then flattens it with X_seq.reshape(n_samples,
    -1). NumPy .reshape() is C-order (row-major, last axis fastest), so
    the flattened column order is confirmed TIME-MAJOR:
        [t-window_f0, t-window_f1, ..., t-window_f(F-1),
         t-window+1_f0, ..., t-1_f0, ..., t-1_f(F-1)]
    i.e. every consecutive block of n_features columns is one timestep,
    oldest timestep first.

    This model reverses that flatten (tf.reshape back to (window,
    n_features), matching how it was built) and tokenizes PER ORIGINAL
    FEATURE, not per flattened column: each feature's own `window`-step
    history gets its own learned linear projection (window -> d_token),
    producing exactly n_features tokens (29 for the multivariate
    variant, 1 for the strict univariate variant) plus one [CLS] token
    -- matching the FT-Transformer paper's "one token per semantic
    column" design, generalized from a per-feature scalar->d_token
    projection to a per-feature window->d_token projection (since each
    "feature" here is a window of `window` values, not a single scalar).
    This is ~(window)x fewer tokens than tokenizing every flattened
    column independently (e.g. 29 tokens instead of 870 for the
    multivariate variant), making attention cost dramatically cheaper
    while staying closer to the paper's actual architecture.

Runtime cost: still the most expensive model in the pool to equal-
budget-search (6 full Keras training runs with early stopping, every
single train() call), but the per-feature tokenization above removes
the ~870-token blow-up that an earlier version of this file had. Timing
one candidate on one real 28-day training window before committing to
the full 6-candidate x 9-model x 3-horizon sweep is still recommended.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

import config as cfg
from feature_prep import (
    to_tabular_windowed, fit_target_scaler, apply_target_scaler, inverse_target_scaler,
)
from evaluation.metrics import performance_score
from models.base_model import BaseModel


class _CLSToken(layers.Layer):
    """Prepends a single learned [CLS] token to the feature-token sequence."""

    def __init__(self, d_token, **kwargs):
        super().__init__(**kwargs)
        self.d_token = d_token

    def build(self, input_shape):
        self.cls = self.add_weight(
            name="cls_token", shape=(1, 1, self.d_token),
            initializer="random_normal", trainable=True,
        )

    def call(self, x):
        batch_size = tf.shape(x)[0]
        cls_tokens = tf.repeat(self.cls, repeats=batch_size, axis=0)
        return tf.concat([cls_tokens, x], axis=1)

    def get_config(self):
        config = super().get_config()
        config.update({"d_token": self.d_token})
        return config


class _WindowedFeatureTokenizer(layers.Layer):
    """Reverses to_tabular_windowed()'s time-major flatten back to
    (window, n_features), then projects EACH ORIGINAL FEATURE's own
    `window`-step history into its own d_token embedding via an
    independent per-feature linear layer (window -> d_token). Produces
    exactly n_features tokens, not window*n_features."""

    def __init__(self, window, n_features, d_token, **kwargs):
        super().__init__(**kwargs)
        self.window = window
        self.n_features = n_features
        self.d_token = d_token

    def build(self, input_shape):
        # One (window -> d_token) weight matrix + bias per ORIGINAL feature.
        self.kernel = self.add_weight(
            name="tokenizer_kernel", shape=(self.n_features, self.window, self.d_token),
            initializer="glorot_uniform", trainable=True,
        )
        self.bias = self.add_weight(
            name="tokenizer_bias", shape=(self.n_features, self.d_token),
            initializer="zeros", trainable=True,
        )

    def call(self, x):
        # x: (batch, window * n_features) -- flat, time-major (see module docstring)
        batch_size = tf.shape(x)[0]
        x = tf.reshape(x, (batch_size, self.window, self.n_features))   # undo the flatten
        x = tf.transpose(x, perm=[0, 2, 1])                              # (batch, n_features, window)
        # (batch, n_features, window) x (n_features, window, d_token) -> (batch, n_features, d_token)
        tokens = tf.einsum("bfw,fwd->bfd", x, self.kernel) + self.bias
        return tokens

    def get_config(self):
        config = super().get_config()
        config.update({"window": self.window, "n_features": self.n_features, "d_token": self.d_token})
        return config


def _build_tabtransformer(window, n_features, d_token, num_heads, num_blocks, ff_mult, dropout, lr):
    """Feature-Tokenizer (per-feature, window-aware) + Transformer encoder
    blocks + CLS regression head."""
    flat_dim = window * n_features
    inputs = keras.Input(shape=(flat_dim,), name="tabular_windowed_features")

    tokens = _WindowedFeatureTokenizer(window, n_features, d_token, name="feature_tokenizer")(inputs)
    x = _CLSToken(d_token, name="cls_token")(tokens)   # (batch, n_features + 1, d_token)

    for b in range(num_blocks):
        ln1 = layers.LayerNormalization(epsilon=1e-6, name=f"ln1_{b}")(x)
        attn = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=max(d_token // num_heads, 1),
            dropout=dropout, name=f"mhsa_{b}",
        )(ln1, ln1)
        x = layers.Add(name=f"resid1_{b}")([x, attn])

        ln2 = layers.LayerNormalization(epsilon=1e-6, name=f"ln2_{b}")(x)
        ff = layers.Dense(d_token * ff_mult, activation="gelu", name=f"ff1_{b}")(ln2)
        ff = layers.Dropout(dropout, name=f"ff_dropout_{b}")(ff)
        ff = layers.Dense(d_token, name=f"ff2_{b}")(ff)
        x = layers.Add(name=f"resid2_{b}")([x, ff])

    x = layers.LayerNormalization(epsilon=1e-6, name="ln_final")(x)
    cls_out = layers.Lambda(lambda t: t[:, 0, :], name="take_cls")(x)
    cls_out = layers.Dropout(dropout, name="head_dropout")(cls_out)
    output = layers.Dense(1, name="regression_head")(cls_out)

    model = keras.Model(inputs=inputs, outputs=output, name="TabTransformer")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr), loss="mse")
    return model


class TabTransformerModel(BaseModel):
    name = "TabTransformer"

    def __init__(self, n_features=None):
        """n_features matches the GRU/LSTM/SVR/TCN/AttentionLSTM constructor
        convention (build_model_pool(n_features) calls every DL model the
        same way). Not strictly required here -- train() derives the true
        per-feature count directly from to_tabular_windowed()'s output shape
        -- but kept as a defensive cross-check: if a caller passes a value
        that disagrees with what the data actually contains (e.g. config's
        FEATURE_COLS changed between pool construction and training), train()
        raises a clear error instead of silently building the wrong-shaped
        tokenizer."""
        self.model = None
        self.best_params = None
        self.y_scaler = None
        self._expected_n_features = n_features

    def _fit_one(self, window, n_features, params, X_tr, y_tr, X_val=None, y_val=None):
        """Build + fit a single candidate. params dict is consumed (popped),
        matching the GRU/LSTM/TCN/ATTLSTM convention of lr/batch_size/epochs/
        early_stop_patience living inside each candidate dict."""
        params = dict(params)  # don't mutate the caller's copy
        lr = params.pop("lr")
        batch_size = params.pop("batch_size")
        epochs = params.pop("epochs")
        patience = params.pop("early_stop_patience")

        model = _build_tabtransformer(window, n_features, lr=lr, **params)

        if X_val is not None:
            model.fit(
                X_tr, y_tr,
                validation_data=(X_val, y_val),
                epochs=epochs,
                batch_size=batch_size,
                verbose=0,
                callbacks=[keras.callbacks.EarlyStopping(
                    monitor="val_loss", patience=patience, restore_best_weights=True,
                )],
            )
        else:
            model.fit(X_tr, y_tr, epochs=epochs, batch_size=batch_size, verbose=0)

        return model

    def train(self, train_df, val_df=None, scaler=None, scale_cols=None, y_scaler=None):
        if y_scaler is None:
            y_scaler = fit_target_scaler(train_df)
        self.y_scaler = y_scaler

        X_tr, y_tr_raw = to_tabular_windowed(train_df)
        y_tr = apply_target_scaler(y_tr_raw, self.y_scaler)

        window = cfg.SEQ_WINDOW
        flat_dim = X_tr.shape[1]
        if flat_dim % window != 0:
            raise ValueError(
                f"TabTransformerModel expected to_tabular_windowed() output width "
                f"({flat_dim}) to be an exact multiple of cfg.SEQ_WINDOW ({window}); "
                f"got a remainder of {flat_dim % window}. This means the time-major "
                f"flatten assumption documented at the top of this file no longer "
                f"holds -- check feature_prep.to_tabular_windowed() / to_sequences()."
            )
        n_features = flat_dim // window

        if self._expected_n_features is not None and self._expected_n_features != n_features:
            raise ValueError(
                f"TabTransformerModel was constructed with n_features="
                f"{self._expected_n_features}, but to_tabular_windowed(train_df) "
                f"actually contains {n_features} features (flat width {flat_dim} "
                f"/ window {window}). This usually means cfg.FEATURE_COLS changed "
                f"between pool construction and training -- check build_model_pool()'s "
                f"n_features argument against len(cfg.FEATURE_COLS)."
            )

        if val_df is None or len(val_df) <= cfg.SEQ_WINDOW:
            params = cfg.TABTRANSFORMER_CANDIDATES[0]
            self.model = self._fit_one(window, n_features, params, X_tr, y_tr)
            self.best_params = params
            return self

        X_val, y_val_raw = to_tabular_windowed(val_df)
        y_val = apply_target_scaler(y_val_raw, self.y_scaler)

        best_score, best_model, best_params = None, None, None
        for params in cfg.TABTRANSFORMER_CANDIDATES:
            candidate = self._fit_one(window, n_features, params, X_tr, y_tr, X_val, y_val)
            preds_scaled = candidate.predict(X_val, verbose=0).ravel()
            preds = inverse_target_scaler(preds_scaled, self.y_scaler)
            score, _, _ = performance_score(y_val_raw, preds)
            if best_score is None or score < best_score:
                best_score, best_model, best_params = score, candidate, params

        self.model = best_model
        self.best_params = best_params
        print(f"    [TabTransformer search] best={best_params} (val_score={best_score:.3f}%)")
        return self

    def predict(self, df, scaler=None, scale_cols=None, y_scaler=None):
        active_y_scaler = y_scaler if y_scaler is not None else self.y_scaler
        if active_y_scaler is None:
            raise ValueError(
                "TabTransformerModel.predict() has no y_scaler available -- "
                "train() must be called (or y_scaler passed explicitly) first."
            )
        X, y_true = to_tabular_windowed(df)
        preds_scaled = self.model.predict(X, verbose=0).ravel()
        preds = inverse_target_scaler(preds_scaled, active_y_scaler)
        return y_true, preds