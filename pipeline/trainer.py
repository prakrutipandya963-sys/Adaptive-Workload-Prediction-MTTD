"""Phase 2 (Training) — builds a fresh model pool and trains each model on the fit window."""

from feature_prep import fit_target_scaler
from models.rf_model import RFModel
from models.gru_model import GRUModel
from models.lstm_model import LSTMModel
from models.svr_model import SVRModel
from models.lgbm_model import LGBMModel
from models.tcn_model import TCNModel
from models.attention_lstm_model import AttentionLSTMModel
from models.xgboost_model import XGBoostModel
from models.tabtransformer_model import TabTransformerModel


def build_model_pool(n_features):
    """Fresh, untrained instances — used both at pipeline init and at every retrain."""
    return {
        "RandomForest": RFModel(),
        "GRU": GRUModel(n_features),
        "LSTM": LSTMModel(n_features),
        "SVR": SVRModel(n_features),
        "LightGBM": LGBMModel(),
        "TCN": TCNModel(n_features),
        "AttentionLSTM": AttentionLSTMModel(n_features),
        "XGBoost": XGBoostModel(),
        "TabTransformer": TabTransformerModel(n_features),
    }


def train_pool(pool, fit_df, val_df):
    """
    Fits a target scaler on THIS training split (fit_df only — no leakage
    from val/test/deploy), then trains every model in the pool against it.
    Refit here on every call means a retrain cycle also gets a fresh
    y_scaler matched to the new training window, same as the feature
    scaler already does upstream.
    """
    y_scaler = fit_target_scaler(fit_df)

    for name, model in pool.items():
        print(f"  training {name}...")
        model.train(fit_df, val_df=val_df, y_scaler=y_scaler)
    return pool, y_scaler