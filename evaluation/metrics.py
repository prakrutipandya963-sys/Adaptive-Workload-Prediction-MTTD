"""
Core evaluation metrics, reproduced exactly from the base paper:
Eq. 2 (RMSE), Eq. 3 (MAE), Eq. 4 (weighted, normalized performance Score).
"""

import numpy as np
import config as cfg


def rmse(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))


def performance_score(y_true, y_pred, w1=cfg.W1_RMSE, w2=cfg.W2_MAE):
    """
    Eq. 4 — normalized, weighted RMSE + MAE, expressed as a percentage.
    Lower is better; 0 = perfect prediction.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    r = rmse(y_true, y_pred)
    m = mae(y_true, y_pred)

    norm_rmse_denom = np.sqrt(np.mean(y_true ** 2)) + 1e-8
    norm_mae_denom = np.mean(y_true) + 1e-8

    score = (w1 * (r / norm_rmse_denom) + w2 * (m / norm_mae_denom)) * 100
    return float(score), r, m


def mape(y_true, y_pred, eps=1e-8):
    """Mean Absolute Percentage Error — used for baseline/EDA comparisons."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean(np.abs((y_true - y_pred) / (y_true + eps))) * 100)
