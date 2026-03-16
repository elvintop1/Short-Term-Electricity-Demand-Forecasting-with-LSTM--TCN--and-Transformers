from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

from .config import save_yaml
from .data import SlidingWindowDataset, prepare_data
from .metrics import compute_per_horizon_metrics, compute_regression_metrics
from .models import build_model
from .utils import count_trainable_parameters, ensure_dir, resolve_device, save_json, set_seed


def _build_optimizer(model: nn.Module, cfg: dict[str, Any]) -> torch.optim.Optimizer:
    name = str(cfg.get('optimizer', 'adam')).lower()
    lr = float(cfg.get('lr', 1e-3))
    weight_decay = float(cfg.get('weight_decay', 0.0))
    if name == 'adam':
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if name == 'adamw':
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    raise ValueError(f'Unsupported optimizer: {name}')


def _build_loss(name: str) -> nn.Module:
    name = name.lower()
    if name == 'mse':
        return nn.MSELoss()
    if name == 'mae':
        return nn.L1Loss()
    if name == 'huber':
        return nn.SmoothL1Loss()
    raise ValueError(f'Unsupported loss: {name}')


def _run_epoch(model: nn.Module, loader, optimizer, loss_fn, device, clip_grad_norm=None) -> float:
    train_mode = optimizer is not None
    model.train(train_mode)
    total_loss = 0.0
    total_count = 0
    for batch in loader:
        x = batch['x'].to(device)
        y = batch['y'].to(device)
        if train_mode:
            optimizer.zero_grad(set_to_none=True)
        preds = model(x)
        loss = loss_fn(preds, y)
        if train_mode:
            loss.backward()
            if clip_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
            optimizer.step()
        total_loss += float(loss.item()) * x.size(0)
        total_count += x.size(0)
    return total_loss / max(total_count, 1)


@torch.no_grad()
def _predict_dataset(model: nn.Module, loader, device, target_scaler):
    model.eval()
    total_loss = 0.0
    total_count = 0
    loss_fn = nn.MSELoss()
    all_y_true, all_y_pred, all_indices = [], [], []
    for batch in loader:
        x = batch['x'].to(device)
        y = batch['y'].to(device)
        preds = model(x)
        loss = loss_fn(preds, y)
        total_loss += float(loss.item()) * x.size(0)
        total_count += x.size(0)
        all_y_true.append(y.cpu().numpy())
        all_y_pred.append(preds.cpu().numpy())
        all_indices.append(batch['index'].cpu().numpy())
    y_true = np.concatenate(all_y_true, axis=0)
    y_pred = np.concatenate(all_y_pred, axis=0)
    sample_indices = np.concatenate(all_indices, axis=0)
    y_true = target_scaler.inverse_transform(y_true)
    y_pred = target_scaler.inverse_transform(y_pred)
    return y_true, y_pred, sample_indices, total_loss / max(total_count, 1)


def _build_predictions_dataframe(dataset: SlidingWindowDataset, y_true: np.ndarray, y_pred: np.ndarray, sample_indices: np.ndarray) -> pd.DataFrame:
    rows = []
    for row_idx, ds_idx in enumerate(sample_indices.tolist()):
        context_end = pd.Timestamp(dataset.context_end_timestamps[ds_idx])
        forecast_times = pd.to_datetime(dataset.forecast_timestamps[ds_idx])
        for h, ts in enumerate(forecast_times, start=1):
            rows.append({
                'sample_index': int(ds_idx),
                'context_end_timestamp': context_end,
                'target_timestamp': pd.Timestamp(ts),
                'horizon_step': int(h),
                'y_true': float(y_true[row_idx, h - 1]),
                'y_pred': float(y_pred[row_idx, h - 1]),
                'abs_error': float(abs(y_true[row_idx, h - 1] - y_pred[row_idx, h - 1])),
            })
    return pd.DataFrame(rows)


def _plot_learning_curves(history_df: pd.DataFrame, out_path: Path) -> None:
    plt.figure(figsize=(8, 4.5))
    plt.plot(history_df['epoch'], history_df['train_loss'], label='train_loss')
    plt.plot(history_df['epoch'], history_df['val_loss'], label='val_loss')
    plt.plot(history_df['epoch'], history_df['val_mae'], label='val_mae')
    plt.xlabel('Epoch')
    plt.ylabel('Value')
    plt.title('Learning Curves')
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _plot_one_step_predictions(pred_df: pd.DataFrame, out_path: Path, max_points: int = 300) -> None:
    one_step = pred_df[pred_df['horizon_step'] == 1].sort_values('target_timestamp')
    if len(one_step) > max_points:
        one_step = one_step.tail(max_points)
    plt.figure(figsize=(10, 4.5))
    plt.plot(one_step['target_timestamp'], one_step['y_true'], label='actual')
    plt.plot(one_step['target_timestamp'], one_step['y_pred'], label='predicted')
    plt.xlabel('Timestamp')
    plt.ylabel('Load')
    plt.title('One-step-ahead Forecasts (test split)')
    plt.legend()
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _plot_last_window(pred_df: pd.DataFrame, out_path: Path) -> None:
    last_sample_idx = pred_df['sample_index'].max()
    window_df = pred_df[pred_df['sample_index'] == last_sample_idx].sort_values('horizon_step')
    plt.figure(figsize=(8, 4.5))
    plt.plot(window_df['target_timestamp'], window_df['y_true'], marker='o', label='actual')
    plt.plot(window_df['target_timestamp'], window_df['y_pred'], marker='o', label='predicted')
    plt.xlabel('Target timestamp')
    plt.ylabel('Load')
    plt.title('Last multi-horizon forecast window')
    plt.legend()
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def run_experiment(config: dict[str, Any]) -> dict[str, Any]:
    seed = int(config.get('seed', 42))
    set_seed(seed)
    output_dir = ensure_dir(config['output_dir'])
    save_yaml(config, output_dir / 'resolved_config.yaml')

    prepared = prepare_data(config)
    device = resolve_device(config.get('training', {}).get('device', 'auto'))
    model = build_model(config['model'], prepared.input_dim, prepared.lookback, prepared.horizon).to(device)
    optimizer = _build_optimizer(model, config['training'])
    loss_fn = _build_loss(str(config['training'].get('loss', 'mse')))

    max_epochs = int(config['training'].get('epochs', 20))
    patience = int(config['training'].get('early_stopping_patience', 5))
    clip_grad_norm = config['training'].get('clip_grad_norm')
    clip_grad_norm = None if clip_grad_norm is None else float(clip_grad_norm)
    monitor = str(config['training'].get('monitor', 'val_mae'))

    history = []
    best_epoch = -1
    best_metric = float('inf')
    best_state = None
    patience_counter = 0

    for epoch in range(1, max_epochs + 1):
        train_loss = _run_epoch(model, prepared.train_loader, optimizer, loss_fn, device, clip_grad_norm)
        y_val_true, y_val_pred, _, val_loss = _predict_dataset(model, prepared.val_loader, device, prepared.target_scaler)
        val_metrics = compute_regression_metrics(y_val_true, y_val_pred)
        row = {
            'epoch': epoch,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'val_mae': val_metrics['mae'],
            'val_rmse': val_metrics['rmse'],
            'val_mape': val_metrics['mape'],
            'val_smape': val_metrics['smape'],
            'val_r2': val_metrics['r2'],
        }
        history.append(row)
        current_metric = row[monitor]
        if current_metric < best_metric:
            best_metric = current_metric
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
            torch.save(best_state, output_dir / 'best_model.pt')
            patience_counter = 0
        else:
            patience_counter += 1
        print(f"Epoch {epoch:03d} | train_loss={train_loss:.5f} | val_mae={row['val_mae']:.5f} | val_rmse={row['val_rmse']:.5f}")
        if patience_counter >= patience:
            print(f'Early stopping triggered at epoch {epoch}.')
            break

    if best_state is None:
        best_state = deepcopy(model.state_dict())
        torch.save(best_state, output_dir / 'best_model.pt')
        best_epoch = len(history)
    model.load_state_dict(best_state)

    y_val_true, y_val_pred, _, val_loss = _predict_dataset(model, prepared.val_loader, device, prepared.target_scaler)
    val_metrics = compute_regression_metrics(y_val_true, y_val_pred)
    y_test_true, y_test_pred, test_indices, test_loss = _predict_dataset(model, prepared.test_loader, device, prepared.target_scaler)
    test_metrics = compute_regression_metrics(y_test_true, y_test_pred)
    per_horizon = compute_per_horizon_metrics(y_test_true, y_test_pred)

    history_df = pd.DataFrame(history)
    history_df.to_csv(output_dir / 'history.csv', index=False)
    pred_df = _build_predictions_dataframe(prepared.test_dataset, y_test_true, y_test_pred, test_indices)
    pred_df.to_csv(output_dir / 'predictions.csv', index=False)
    pd.DataFrame(per_horizon).to_csv(output_dir / 'per_horizon_metrics.csv', index=False)
    _plot_learning_curves(history_df, output_dir / 'learning_curves.png')
    _plot_one_step_predictions(pred_df, output_dir / 'one_step_forecast.png')
    _plot_last_window(pred_df, output_dir / 'last_window_forecast.png')

    metrics = {
        'experiment_name': config.get('experiment_name'),
        'seed': seed,
        'output_dir': str(output_dir),
        'device': str(device),
        'model_name': config['model']['name'],
        'trainable_parameters': count_trainable_parameters(model),
        'num_features': prepared.input_dim,
        'feature_columns': prepared.feature_columns,
        'target_column': prepared.target_column,
        'lookback': prepared.lookback,
        'horizon': prepared.horizon,
        'best_epoch': best_epoch,
        'best_monitor_value': best_metric,
        'final_val_loss_scaled': val_loss,
        'final_test_loss_scaled': test_loss,
        'val_metrics': val_metrics,
        'test_metrics': test_metrics,
    }
    save_json(metrics, output_dir / 'metrics.json')
    return metrics
