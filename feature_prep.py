"""
Scaling (fit on train only) and sequence windowing for the DL models.
RF uses point-in-time features directly (lag features already encode
recent history — no separate windowing needed for RF).

Target scaling
--------------
`target` (the horizon-shifted `total_requests`) is left in raw units by
data_loader.add_horizon_target and is NOT part of FEATURE_COLS, so the
feature scaler above never touches it. RandomForest is scale-invariant
and fits that raw target fine. GRU/LSTM/BiLSTM do not: their weights
start near zero and, with a small learning rate and few epochs, they
never manage to shift a Dense(1) output up to a target whose scale is
~10^4-10^5, so they get stuck predicting ~0 (MAE/RMSE collapsing to the
target's own mean/std). fit_target_scaler / apply_target_scaler /
inverse_target_scaler fix this by standardizing the target for training
and un-standardizing predictions back to raw units at inference time.
"""

import numpy as np
from sklearn.preprocessing import StandardScaler
import config as cfg


def fit_scaler(train_df):
    scale_cols = [c for c in cfg.FEATURE_COLS if c not in cfg.NO_SCALE_COLS]
    scaler = StandardScaler()
    scaler.fit(train_df[scale_cols].values)
    return scaler, scale_cols


def apply_scaler(df, scaler, scale_cols):
    df = df.copy()
    df[scale_cols] = scaler.transform(df[scale_cols].values)
    return df


def fit_target_scaler(train_df, target_col="target"):
    """Fit on the training split's target only (no leakage from val/test/deploy)."""
    y_scaler = StandardScaler()
    y_scaler.fit(train_df[[target_col]].values)
    return y_scaler


def apply_target_scaler(y, y_scaler):
    """Raw target array -> scaled target array (for feeding into model.fit)."""
    y = np.asarray(y).reshape(-1, 1)
    return y_scaler.transform(y).flatten()


def inverse_target_scaler(y_scaled, y_scaler):
    """Scaled model output -> raw units (for comparison/scoring)."""
    y_scaled = np.asarray(y_scaled).reshape(-1, 1)
    return y_scaler.inverse_transform(y_scaled).flatten()


def to_tabular(df):
    """
    DEPRECATED for RF as of the RF-windowing fix — kept only for
    reference/backward-compat. Point-in-time feature matrix, NO window:
    RF using this sees a single current-timestep row with zero history,
    which does not match how the base paper's RF was fed (see
    to_tabular_windowed below) and unfairly cripples RF in the strict
    univariate variant (FEATURE_COLS=["total_requests"]), since it would
    get literally one raw number with no memory of the past at all.
    """
    X = df[cfg.FEATURE_COLS].values
    y = df["target"].values
    return X, y


def to_tabular_windowed(df, window=cfg.SEQ_WINDOW):
    """
    For RF: same sliding-window history GRU/LSTM/BiLSTM get via
    to_sequences(), just flattened into columns instead of kept as a 3D
    sequence — this is how the base paper actually fed RF/SVR ("the
    dataset must be converted into a tabular form compatible with the
    supervised learning problem", using "a sliding window of n minutes").

    Internally reuses to_sequences() so RF is evaluated over the EXACT
    same rows/alignment as the DL models (to_tabular's old point-in-time
    version started from row 0, while to_sequences starts from row
    `window` — meaning RF and the DL models used to be scored over
    different row counts; this also fixes that inconsistency).

    Shape: (n_samples, window * n_features_in_FEATURE_COLS).
    For the strict univariate variant (FEATURE_COLS=["total_requests"]),
    this reproduces the paper's RF setup almost exactly: 30 lag columns
    of total_requests -> predict the next (horizon-shifted) value.
    """
    X_seq, y = to_sequences(df, window=window)   # (n_samples, window, n_features), (n_samples,)
    n_samples = X_seq.shape[0]
    X = X_seq.reshape(n_samples, -1)              # flatten window x features -> columns
    return X, y


def to_sequences(df, window=cfg.SEQ_WINDOW):
    """
    For GRU/LSTM/BiLSTM: sliding window of `window` past steps -> predict
    target at the row immediately following the window (target already
    horizon-shifted upstream in data_loader.add_horizon_target).

    Always returns y in RAW units. Models scale it themselves for training
    (via apply_target_scaler) and inverse-transform their predictions back
    (via inverse_target_scaler) — keeping this function's output consistently
    raw avoids accidentally comparing scaled vs. unscaled values downstream.
    """
    feats = df[cfg.FEATURE_COLS].values
    targets = df["target"].values

    X, y = [], []
    for i in range(window, len(df)):
        X.append(feats[i - window:i, :])
        y.append(targets[i - 1])   # target aligned with last row in window
    return np.array(X), np.array(y)
