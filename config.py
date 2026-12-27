"""
Central configuration for MTTD Extended pipeline.

This configuration supports three retraining-threshold methods:

1. paper    Original MTTD threshold (Eq. 5 / Eq. 6)
2. rolling  Rolling Mean + k * Rolling Standard Deviation
3. mad      Rolling Median + k * 1.4826 * MAD

Select the method with an environment variable:

    MTTD_THRESHOLD_VARIANT=paper
    MTTD_THRESHOLD_VARIANT=rolling
    MTTD_THRESHOLD_VARIANT=mad

Default:
    paper

For "rolling" and "mad" there is NO paper-threshold fallback. The score
history is seeded from the active model's held-out TEST-WINDOW daily scores
(TEST_DAYS = 7 scores) and re-seeded after every retraining.

Optional overrides for sensitivity runs (all default to the values below):

    MTTD_K                 e.g. 1.5, 2.0, 2.5, 3.0
    MTTD_MIN_REL_SPREAD    e.g. 0.0, 0.05, 0.10
    MTTD_EXCLUDE_BREACHES  true / false

Horizon:
    5-min  -> HORIZON_STEPS = 1
    1-hour -> HORIZON_STEPS = 12
    1-day  -> HORIZON_STEPS = 288

Feature variant:
    multivariate
    univariate
"""


import os


# ============================================================
# SMALL ENV HELPERS
# ============================================================

def _env_float(name, default):
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    return float(value)


def _env_bool(name, default):
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in ("1", "true", "yes", "y")


# ============================================================
# FEATURE VARIANT
# ============================================================

# Options:
#   "multivariate"
#   "univariate"
#
# Default = multivariate

FEATURE_VARIANT = os.environ.get(
    "MTTD_FEATURE_VARIANT",
    "multivariate"
).strip().lower()

if FEATURE_VARIANT not in ("multivariate", "univariate"):
    raise ValueError(
        f"Unknown MTTD_FEATURE_VARIANT={FEATURE_VARIANT!r} — "
        f"expected 'multivariate' or 'univariate'."
    )


# ============================================================
# HORIZON
# ============================================================

# 1 step   = 5 minutes
# 12 steps = 1 hour
# 288 steps = 1 day

HORIZON_STEPS = 1
HORIZON_NAME = "5min"


# ============================================================
# DATA SPLIT
# ============================================================

TRAIN_DAYS = 28
TEST_DAYS = 7
DEPLOY_DAYS = 100

# Number of 5-minute intervals in one day
STEPS_PER_DAY = 288


# ============================================================
# VALIDATION
# ============================================================

# Last 3 days of training window are used for validation.
#
# Effective training period:
#     28 days total
#     25 days training
#      3 days validation

VAL_DAYS = 3


# ============================================================
# DEPLOYMENT CYCLE
# ============================================================

# One deployment cycle = one day.
#
# Therefore:
#     CYCLE_STEPS = 288
#
# The adaptive threshold operates on deployment-cycle scores,
# not on individual 5-minute rows.

CYCLE_STEPS = STEPS_PER_DAY


# ============================================================
# SEQUENCE WINDOW
# ============================================================

# Lookback window used by deep-learning and windowed models.

SEQ_WINDOW = 30


# ============================================================
# TARGET
# ============================================================

TARGET_COL = "total_requests"


# ============================================================
# MULTIVARIATE FEATURES
# ============================================================

MULTIVARIATE_FEATURE_COLS = [

    # Request / error statistics
    "successful_requests",
    "error_count",
    "error_rate",

    # Data-center request distribution
    "dc1_requests",
    "dc2_requests",
    "dc3_requests",
    "dc4_requests",
    "dc5_requests",
    "dc6_requests",
    "dc7_requests",

    # HTTP method statistics
    "get_requests",
    "post_requests",
    "get_ratio",

    # Load indicators
    "client_load",
    "server_load",

    # Response-time statistics
    "avg_response_time",
    "median_response_time",
    "response_time_std",

    # Cyclical time features
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",

    # Calendar indicators
    "is_weekend",
    "is_business_hour",

    # Lag features
    "requests_lag_1",
    "requests_lag_12",
    "requests_lag_288",

    # Workload dynamics
    "workload_growth_rate",

    # Autoregressive target
    "total_requests",
]


# ============================================================
# UNIVARIATE FEATURES
# ============================================================

# Strict univariate setup:
# only total_requests is used.

UNIVARIATE_FEATURE_COLS = [
    "total_requests",
]


# ============================================================
# ACTIVE FEATURE SET
# ============================================================

FEATURE_COLS = (
    UNIVARIATE_FEATURE_COLS
    if FEATURE_VARIANT == "univariate"
    else MULTIVARIATE_FEATURE_COLS
)


# ============================================================
# FEATURES NOT TO SCALE
# ============================================================

_NO_SCALE_CANDIDATES = [
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
    "is_weekend",
    "is_business_hour",
]

NO_SCALE_COLS = [
    c for c in _NO_SCALE_CANDIDATES
    if c in FEATURE_COLS
]


# ============================================================
# SCORE FORMULA
# ============================================================

# Combined normalized RMSE + MAE score.
#
# Score = W1 * normalized_RMSE
#       + W2 * normalized_MAE
#
# IMPORTANT: the same normalisation must be used for the test-window
# daily scores (threshold seeding) and the deployment-day scores.

W1_RMSE = 0.5
W2_MAE = 0.5


# ============================================================
# ORIGINAL MTTD THRESHOLD
# ============================================================

# Original paper Eq. 5 / Eq. 6 parameters.
#
# Used by the "paper" baseline variant only. The "rolling" and "mad"
# variants never fall back to these values.

L1 = 0.75
L2 = 0.50


# ============================================================
# THRESHOLD VARIANT
# ============================================================

# Available threshold methods:
#
#   "paper"
#       Original MTTD Eq. 5 / Eq. 6 threshold
#           T = previous_score * (1 + L1)   before a breach
#           T = previous_score * (1 + L2)   after a breach
#
#   "rolling"
#       T = rolling_mean + k * max(rolling_std, min_rel_spread * rolling_mean)
#
#   "mad"
#       T = rolling_median
#           + k * max(1.4826 * MAD, min_rel_spread * rolling_median)
#       where MAD = median(|x - rolling_median|)
#
# Default:
#       paper

THRESHOLD_VARIANT = os.environ.get(
    "MTTD_THRESHOLD_VARIANT",
    "paper"
).strip().lower()

if THRESHOLD_VARIANT not in ("paper", "rolling", "mad"):
    raise ValueError(
        f"Unknown MTTD_THRESHOLD_VARIANT={THRESHOLD_VARIANT!r} — "
        f"expected 'paper', 'rolling' or 'mad'."
    )


# ============================================================
# ADAPTIVE THRESHOLD PARAMETERS ("rolling" and "mad")
# ============================================================

# The threshold is calculated from PREVIOUS deployment-cycle scores.
#
# IMPORTANT:
#
# The current score is never included when calculating the threshold
# for that same cycle.
#
# Seeding:
#   The history starts with the active model's test-window daily scores
#   (TEST_DAYS = 7) and is re-seeded after every retraining. The window
#   then grows from the seed size up to window_n as deployment scores
#   arrive. One deployment cycle = one day.

_DEFAULT_K = 2.0
_DEFAULT_MIN_REL_SPREAD = 0.05
_DEFAULT_EXCLUDE_BREACHES = False

ROLLING_THRESHOLD_PARAMS = {

    # Maximum number of previous deployment cycles kept in the window.
    "window_n": 20,

    # Sensitivity parameter.
    #
    # Threshold = baseline + k * spread
    "k": _env_float("MTTD_K", _DEFAULT_K),

    # Minimum number of seed scores required (statistics need >= 2 points).
    # With seeding from the test window this must be <= TEST_DAYS.
    "min_periods": 5,

    # Number of consecutive threshold breaches required
    # before retraining.
    #
    # Primary experiment:
    #     2 successive breaches
    "breach_limit": 2,

    # The spread is never allowed to fall below this fraction of the
    # baseline (mean or median). Prevents a very calm seed window from
    # placing the threshold almost on top of the baseline.
    "min_rel_spread": _env_float(
        "MTTD_MIN_REL_SPREAD", _DEFAULT_MIN_REL_SPREAD
    ),

    # If True, a breaching score is NOT added to the score history
    # (ablation). Default False so that the statistic is the only
    # difference between the "rolling" and "mad" variants.
    "exclude_breaches": _env_bool(
        "MTTD_EXCLUDE_BREACHES", _DEFAULT_EXCLUDE_BREACHES
    ),
}

if THRESHOLD_VARIANT != "paper":
    if TEST_DAYS < ROLLING_THRESHOLD_PARAMS["min_periods"]:
        raise ValueError(
            f"TEST_DAYS={TEST_DAYS} is smaller than min_periods="
            f"{ROLLING_THRESHOLD_PARAMS['min_periods']}; the threshold "
            f"history cannot be seeded from the test window."
        )


# ============================================================
# RANDOM SEED
# ============================================================

RANDOM_SEED = 42


# ============================================================
# RANDOM FOREST HYPERPARAMETER CANDIDATES
# ============================================================

RF_CANDIDATES = [

    dict(
        n_estimators=200,
        max_depth=7,
        min_samples_leaf=8,
        min_samples_split=6,
        max_features="sqrt"
    ),

    dict(
        n_estimators=300,
        max_depth=9,
        min_samples_leaf=12,
        min_samples_split=8,
        max_features="sqrt"
    ),

    dict(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=6,
        min_samples_split=6,
        max_features="sqrt"
    ),

    dict(
        n_estimators=400,
        max_depth=15,
        min_samples_leaf=4,
        min_samples_split=4,
        max_features="sqrt"
    ),

    dict(
        n_estimators=300,
        max_depth=9,
        min_samples_leaf=8,
        min_samples_split=8,
        max_features="log2"
    ),

    dict(
        n_estimators=200,
        max_depth=20,
        min_samples_leaf=2,
        min_samples_split=4,
        max_features="sqrt"
    ),
]


# ============================================================
# GRU HYPERPARAMETER CANDIDATES
# ============================================================

GRU_CANDIDATES = [

    dict(
        units_1=32,
        units_2=16,
        dropout=0.2,
        lr=1e-3,
        batch_size=64,
        epochs=100,
        early_stop_patience=6
    ),

    dict(
        units_1=32,
        units_2=16,
        dropout=0.3,
        lr=1e-3,
        batch_size=64,
        epochs=100,
        early_stop_patience=6
    ),

    dict(
        units_1=64,
        units_2=32,
        dropout=0.3,
        lr=1e-3,
        batch_size=64,
        epochs=100,
        early_stop_patience=6
    ),

    dict(
        units_1=64,
        units_2=32,
        dropout=0.3,
        lr=5e-4,
        batch_size=32,
        epochs=100,
        early_stop_patience=6
    ),

    dict(
        units_1=48,
        units_2=24,
        dropout=0.25,
        lr=1e-3,
        batch_size=128,
        epochs=100,
        early_stop_patience=6
    ),

    dict(
        units_1=32,
        units_2=16,
        dropout=0.4,
        lr=2e-3,
        batch_size=64,
        epochs=100,
        early_stop_patience=6
    ),
]


# ============================================================
# LSTM HYPERPARAMETER CANDIDATES
# ============================================================

LSTM_CANDIDATES = [

    dict(
        units_1=32,
        units_2=16,
        dropout=0.2,
        lr=1e-3,
        batch_size=64,
        epochs=100,
        early_stop_patience=6
    ),

    dict(
        units_1=32,
        units_2=16,
        dropout=0.3,
        lr=1e-3,
        batch_size=64,
        epochs=100,
        early_stop_patience=6
    ),

    dict(
        units_1=64,
        units_2=32,
        dropout=0.3,
        lr=1e-3,
        batch_size=64,
        epochs=100,
        early_stop_patience=6
    ),

    dict(
        units_1=64,
        units_2=32,
        dropout=0.3,
        lr=5e-4,
        batch_size=32,
        epochs=100,
        early_stop_patience=6
    ),

    dict(
        units_1=48,
        units_2=24,
        dropout=0.25,
        lr=1e-3,
        batch_size=128,
        epochs=100,
        early_stop_patience=6
    ),

    dict(
        units_1=32,
        units_2=16,
        dropout=0.4,
        lr=2e-3,
        batch_size=64,
        epochs=100,
        early_stop_patience=6
    ),
]


# ============================================================
# SVR HYPERPARAMETER CANDIDATES
# ============================================================

SVR_CANDIDATES = [

    dict(
        kernel="rbf",
        C=1,
        epsilon=0.01,
        gamma="scale"
    ),

    dict(
        kernel="rbf",
        C=10,
        epsilon=0.01,
        gamma="scale"
    ),

    dict(
        kernel="rbf",
        C=50,
        epsilon=0.05,
        gamma="scale"
    ),

    dict(
        kernel="rbf",
        C=10,
        epsilon=0.005,
        gamma="auto"
    ),

    dict(
        kernel="rbf",
        C=100,
        epsilon=0.1,
        gamma="scale"
    ),

    dict(
        kernel="linear",
        C=10,
        epsilon=0.01,
        gamma="scale"
    ),
]


# ============================================================
# LIGHTGBM HYPERPARAMETER CANDIDATES
# ============================================================

LGBM_CANDIDATES = [

    dict(
        n_estimators=200,
        max_depth=5,
        num_leaves=15,
        learning_rate=0.05,
        min_child_samples=20
    ),

    dict(
        n_estimators=300,
        max_depth=6,
        num_leaves=31,
        learning_rate=0.05,
        min_child_samples=15
    ),

    dict(
        n_estimators=300,
        max_depth=7,
        num_leaves=31,
        learning_rate=0.03,
        min_child_samples=20
    ),

    dict(
        n_estimators=500,
        max_depth=8,
        num_leaves=63,
        learning_rate=0.02,
        min_child_samples=10
    ),

    dict(
        n_estimators=200,
        max_depth=-1,
        num_leaves=31,
        learning_rate=0.1,
        min_child_samples=20
    ),

    dict(
        n_estimators=400,
        max_depth=6,
        num_leaves=20,
        learning_rate=0.05,
        min_child_samples=25
    ),
]


# ============================================================
# XGBOOST HYPERPARAMETER CANDIDATES
# ============================================================

XGB_CANDIDATES = [

    dict(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9
    ),

    dict(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9
    ),

    dict(
        n_estimators=300,
        max_depth=7,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8
    ),

    dict(
        n_estimators=500,
        max_depth=8,
        learning_rate=0.02,
        subsample=0.8,
        colsample_bytree=0.8
    ),

    dict(
        n_estimators=200,
        max_depth=12,
        learning_rate=0.10,
        subsample=1.0,
        colsample_bytree=1.0
    ),

    dict(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.7
    ),
]


# ============================================================
# TCN HYPERPARAMETER CANDIDATES
# ============================================================

TCN_CANDIDATES = [

    dict(
        filters=32,
        kernel_size=3,
        num_blocks=3,
        dropout=0.2,
        lr=1e-3,
        batch_size=64,
        epochs=100,
        early_stop_patience=6
    ),

    dict(
        filters=32,
        kernel_size=3,
        num_blocks=4,
        dropout=0.2,
        lr=1e-3,
        batch_size=64,
        epochs=100,
        early_stop_patience=6
    ),

    dict(
        filters=48,
        kernel_size=3,
        num_blocks=4,
        dropout=0.3,
        lr=1e-3,
        batch_size=64,
        epochs=100,
        early_stop_patience=6
    ),

    dict(
        filters=64,
        kernel_size=3,
        num_blocks=3,
        dropout=0.3,
        lr=5e-4,
        batch_size=32,
        epochs=100,
        early_stop_patience=6
    ),

    dict(
        filters=32,
        kernel_size=5,
        num_blocks=3,
        dropout=0.25,
        lr=1e-3,
        batch_size=128,
        epochs=100,
        early_stop_patience=6
    ),

    dict(
        filters=48,
        kernel_size=5,
        num_blocks=4,
        dropout=0.2,
        lr=2e-3,
        batch_size=64,
        epochs=100,
        early_stop_patience=6
    ),
]


# ============================================================
# ATTENTION-LSTM HYPERPARAMETER CANDIDATES
# ============================================================

ATTLSTM_CANDIDATES = [

    dict(
        lstm_units=32,
        num_heads=2,
        key_dim=16,
        dense_units=16,
        dropout=0.2,
        lr=1e-3,
        batch_size=64,
        epochs=100,
        early_stop_patience=6
    ),

    dict(
        lstm_units=32,
        num_heads=2,
        key_dim=16,
        dense_units=16,
        dropout=0.3,
        lr=1e-3,
        batch_size=64,
        epochs=100,
        early_stop_patience=6
    ),

    dict(
        lstm_units=64,
        num_heads=4,
        key_dim=16,
        dense_units=32,
        dropout=0.3,
        lr=1e-3,
        batch_size=64,
        epochs=100,
        early_stop_patience=6
    ),

    dict(
        lstm_units=64,
        num_heads=4,
        key_dim=32,
        dense_units=32,
        dropout=0.3,
        lr=5e-4,
        batch_size=32,
        epochs=100,
        early_stop_patience=6
    ),

    dict(
        lstm_units=48,
        num_heads=2,
        key_dim=24,
        dense_units=24,
        dropout=0.25,
        lr=1e-3,
        batch_size=128,
        epochs=100,
        early_stop_patience=6
    ),

    dict(
        lstm_units=32,
        num_heads=4,
        key_dim=16,
        dense_units=16,
        dropout=0.4,
        lr=2e-3,
        batch_size=64,
        epochs=100,
        early_stop_patience=6
    ),
]


# ============================================================
# TABULAR TRANSFORMER HYPERPARAMETER CANDIDATES
# ============================================================

TABTRANSFORMER_CANDIDATES = [

    dict(
        d_token=16,
        num_heads=2,
        num_blocks=1,
        ff_mult=2,
        dropout=0.2,
        lr=1e-3,
        batch_size=64,
        epochs=100,
        early_stop_patience=6
    ),

    dict(
        d_token=24,
        num_heads=2,
        num_blocks=1,
        ff_mult=2,
        dropout=0.2,
        lr=1e-3,
        batch_size=64,
        epochs=100,
        early_stop_patience=6
    ),

    dict(
        d_token=32,
        num_heads=4,
        num_blocks=2,
        ff_mult=2,
        dropout=0.3,
        lr=1e-3,
        batch_size=64,
        epochs=100,
        early_stop_patience=6
    ),

    dict(
        d_token=32,
        num_heads=4,
        num_blocks=2,
        ff_mult=4,
        dropout=0.3,
        lr=5e-4,
        batch_size=32,
        epochs=100,
        early_stop_patience=6
    ),

    dict(
        d_token=48,
        num_heads=4,
        num_blocks=2,
        ff_mult=4,
        dropout=0.25,
        lr=1e-3,
        batch_size=128,
        epochs=100,
        early_stop_patience=6
    ),

    dict(
        d_token=32,
        num_heads=4,
        num_blocks=1,
        ff_mult=2,
        dropout=0.4,
        lr=2e-3,
        batch_size=64,
        epochs=100,
        early_stop_patience=6
    ),
]


# ============================================================
# DATA / RESULT PATHS
# ============================================================

RAW_DATA_PATH = "DATA/raw/mttd_features_29_clean.csv"

PROCESSED_DIR = "DATA/processed"


# ============================================================
# RESULTS DIRECTORY
# ============================================================

# Original paper threshold (baseline):
#
#     results/<feature_variant>/
#
# Adaptive thresholds:
#
#     results/<feature_variant>/rolling_threshold/
#     results/<feature_variant>/mad_threshold/
#
# Non-default settings add a suffix so that sensitivity runs and
# ablations never overwrite each other or the baseline:
#
#     _excl        exclude_breaches = True
#     _k<value>    k different from 2.0
#     _f<value>    min_rel_spread different from 0.05
#
# e.g. results/multivariate/mad_threshold_k2.5_f0.1/

if THRESHOLD_VARIANT == "paper":

    RESULTS_DIR = f"results/{FEATURE_VARIANT}"

else:

    _suffix = ""

    if ROLLING_THRESHOLD_PARAMS["exclude_breaches"]:
        _suffix += "_excl"

    if ROLLING_THRESHOLD_PARAMS["k"] != _DEFAULT_K:
        _suffix += f"_k{ROLLING_THRESHOLD_PARAMS['k']:g}"

    if (
        ROLLING_THRESHOLD_PARAMS["min_rel_spread"]
        != _DEFAULT_MIN_REL_SPREAD
    ):
        _suffix += f"_f{ROLLING_THRESHOLD_PARAMS['min_rel_spread']:g}"

    RESULTS_DIR = (
        f"results/{FEATURE_VARIANT}/{THRESHOLD_VARIANT}_threshold{_suffix}"
    )