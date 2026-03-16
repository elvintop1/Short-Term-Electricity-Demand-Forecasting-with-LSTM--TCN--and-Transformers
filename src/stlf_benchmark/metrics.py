from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def mean_absolute_percentage_error(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    denom = np.maximum(np.abs(y_true), eps)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)


def symmetric_mean_absolute_percentage_error(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    denom = np.maximum(np.abs(y_true) + np.abs(y_pred), eps)
    return float(np.mean(2.0 * np.abs(y_pred - y_true) / denom) * 100.0)


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_true_flat = y_true.reshape(-1)
    y_pred_flat = y_pred.reshape(-1)
    mae = mean_absolute_error(y_true_flat, y_pred_flat)
    rmse = float(np.sqrt(mean_squared_error(y_true_flat, y_pred_flat)))
    mape = mean_absolute_percentage_error(y_true_flat, y_pred_flat)
    smape = symmetric_mean_absolute_percentage_error(y_true_flat, y_pred_flat)
    r2 = r2_score(y_true_flat, y_pred_flat)
    return {
        "mae": float(mae),
        "rmse": rmse,
        "mape": float(mape),
        "smape": float(smape),
        "r2": float(r2),
    }


def compute_per_horizon_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> list[dict[str, float]]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.ndim != 2 or y_pred.ndim != 2:
        raise ValueError("Expected [num_samples, horizon].")
    rows = []
    for h in range(y_true.shape[1]):
        row = {"horizon_step": h + 1}
        row.update(compute_regression_metrics(y_true[:, h], y_pred[:, h]))
        rows.append(row)
    return rows
