from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from .features import add_time_features


@dataclass
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    def __post_init__(self) -> None:
        self.mean = np.asarray(self.mean, dtype=np.float32)
        self.std = np.asarray(self.std, dtype=np.float32)
        self.std = np.where(np.abs(self.std) < 1e-8, 1.0, self.std).astype(np.float32)

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean) / self.std

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        return values * self.std + self.mean


class SlidingWindowDataset(Dataset):
    def __init__(self, features: np.ndarray, target: np.ndarray, timestamps: np.ndarray, sample_indices: Sequence[tuple[int, int]], horizon: int) -> None:
        self.features = torch.tensor(features, dtype=torch.float32)
        self.target = torch.tensor(target, dtype=torch.float32)
        self.timestamps = np.asarray(timestamps)
        self.sample_indices = list(sample_indices)
        self.horizon = int(horizon)
        self.context_end_timestamps = np.asarray([self.timestamps[a - 1] for _, a in self.sample_indices], dtype='datetime64[ns]')
        self.forecast_timestamps = np.asarray([self.timestamps[a:a + self.horizon] for _, a in self.sample_indices], dtype='datetime64[ns]')

    def __len__(self) -> int:
        return len(self.sample_indices)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        start, anchor = self.sample_indices[idx]
        return {
            'x': self.features[start:anchor],
            'y': self.target[anchor:anchor + self.horizon],
            'index': torch.tensor(idx, dtype=torch.long),
        }


@dataclass
class PreparedData:
    df: pd.DataFrame
    feature_columns: list[str]
    target_column: str
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    train_dataset: SlidingWindowDataset
    val_dataset: SlidingWindowDataset
    test_dataset: SlidingWindowDataset
    feature_scaler: Standardizer
    target_scaler: Standardizer
    lookback: int
    horizon: int
    input_dim: int
    train_end: int
    val_end: int


def _dedupe_keep_order(values: Sequence[str]) -> list[str]:
    seen = set()
    result = []
    for v in values:
        if v not in seen:
            seen.add(v)
            result.append(v)
    return result


def _build_sample_indices(n: int, lookback: int, horizon: int, train_end: int, val_end: int):
    train_samples, val_samples, test_samples = [], [], []
    for anchor in range(lookback, n - horizon + 1):
        start = anchor - lookback
        target_end = anchor + horizon - 1
        if target_end < train_end:
            train_samples.append((start, anchor))
        elif anchor >= train_end and target_end < val_end:
            val_samples.append((start, anchor))
        elif anchor >= val_end and target_end < n:
            test_samples.append((start, anchor))
    return train_samples, val_samples, test_samples


def prepare_data(config: dict) -> PreparedData:
    data_cfg = config['data']
    df = pd.read_csv(data_cfg['csv_path'])
    timestamp_col = data_cfg['timestamp_col']
    target_col = data_cfg['target_col']
    df[timestamp_col] = pd.to_datetime(df[timestamp_col])
    df = df.sort_values(timestamp_col).drop_duplicates(subset=[timestamp_col]).dropna().reset_index(drop=True)

    base_feature_cols = list(data_cfg.get('base_feature_cols', []))
    include_target_history = bool(data_cfg.get('include_target_history', True))
    use_time_features = bool(data_cfg.get('use_time_features', True))

    time_cols = []
    if use_time_features:
        df, time_cols = add_time_features(df, timestamp_col)

    feature_columns = []
    if include_target_history:
        feature_columns.append(target_col)
    feature_columns.extend(base_feature_cols)
    feature_columns.extend(time_cols)
    feature_columns = _dedupe_keep_order(feature_columns)
    if not feature_columns:
        raise ValueError('No input features selected.')

    for col in feature_columns + [target_col]:
        if col not in df.columns:
            raise KeyError(f'Missing required column: {col}')

    feature_values = df[feature_columns].to_numpy(dtype=np.float32)
    target_values = df[target_col].to_numpy(dtype=np.float32)
    timestamps = pd.to_datetime(df[timestamp_col]).to_numpy(dtype='datetime64[ns]')

    lookback = int(data_cfg['lookback'])
    horizon = int(data_cfg['horizon'])
    batch_size = int(data_cfg.get('batch_size', 64))
    num_workers = int(data_cfg.get('num_workers', 0))

    train_ratio = float(data_cfg.get('train_ratio', 0.7))
    val_ratio = float(data_cfg.get('val_ratio', 0.15))
    test_ratio = float(data_cfg.get('test_ratio', 0.15))
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError('Train/val/test ratios must sum to 1.0')

    n = len(df)
    if n < lookback + horizon + 10:
        raise ValueError('Dataset too small for the configured lookback and horizon.')

    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    feature_scaler = Standardizer(feature_values[:train_end].mean(axis=0), feature_values[:train_end].std(axis=0))
    target_scaler = Standardizer(np.array(target_values[:train_end].mean()), np.array(target_values[:train_end].std()))
    if bool(data_cfg.get('normalize', True)):
        feature_values = feature_scaler.transform(feature_values)
        target_values = target_scaler.transform(target_values)

    train_samples, val_samples, test_samples = _build_sample_indices(n, lookback, horizon, train_end, val_end)
    if not train_samples or not val_samples or not test_samples:
        raise ValueError('One split has no windows. Reduce lookback/horizon or use more data.')

    train_dataset = SlidingWindowDataset(feature_values, target_values, timestamps, train_samples, horizon)
    val_dataset = SlidingWindowDataset(feature_values, target_values, timestamps, val_samples, horizon)
    test_dataset = SlidingWindowDataset(feature_values, target_values, timestamps, test_samples, horizon)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return PreparedData(
        df=df,
        feature_columns=feature_columns,
        target_column=target_col,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        feature_scaler=feature_scaler,
        target_scaler=target_scaler,
        lookback=lookback,
        horizon=horizon,
        input_dim=len(feature_columns),
        train_end=train_end,
        val_end=val_end,
    )
