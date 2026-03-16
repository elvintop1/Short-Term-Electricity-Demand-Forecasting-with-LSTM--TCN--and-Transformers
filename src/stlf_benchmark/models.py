from __future__ import annotations

from typing import Any

import torch
from torch import nn


class LinearForecaster(nn.Module):
    def __init__(self, input_dim: int, lookback: int, horizon: int) -> None:
        super().__init__()
        self.head = nn.Linear(input_dim * lookback, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x.reshape(x.size(0), -1))


class LSTMForecaster(nn.Module):
    def __init__(self, input_dim: int, horizon: int, hidden_size: int = 128, num_layers: int = 2, dropout: float = 0.1) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_size, num_layers=num_layers, dropout=(dropout if num_layers > 1 else 0.0), batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(self.dropout(out[:, -1, :]))


class Chomp1d(nn.Module):
    def __init__(self, chomp_size: int) -> None:
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x if self.chomp_size == 0 else x[:, :, :-self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation),
            Chomp1d(padding),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding, dilation=dilation),
            Chomp1d(padding),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.downsample = nn.Conv1d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else None
        self.activation = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        residual = x if self.downsample is None else self.downsample(x)
        return self.activation(out + residual)


class TCNForecaster(nn.Module):
    def __init__(self, input_dim: int, horizon: int, hidden_size: int = 128, num_layers: int = 4, kernel_size: int = 3, dropout: float = 0.1) -> None:
        super().__init__()
        layers = []
        in_channels = input_dim
        for i in range(num_layers):
            layers.append(TemporalBlock(in_channels, hidden_size, kernel_size, 2 ** i, dropout))
            in_channels = hidden_size
        self.network = nn.Sequential(*layers)
        self.head = nn.Linear(hidden_size, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.network(x.transpose(1, 2))
        return self.head(out[:, :, -1])


class LearnedPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int) -> None:
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pos_embedding[:, :x.size(1), :]


class TransformerForecaster(nn.Module):
    def __init__(self, input_dim: int, lookback: int, horizon: int, d_model: int = 128, nhead: int = 4, num_layers: int = 3, dim_feedforward: int = 256, dropout: float = 0.1, pooling: str = 'last') -> None:
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.positional = LearnedPositionalEncoding(d_model, lookback)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation='gelu',
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.pooling = pooling
        self.head = nn.Linear(d_model, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x)
        x = self.positional(x)
        x = self.encoder(x)
        pooled = x.mean(dim=1) if self.pooling == 'mean' else x[:, -1, :]
        return self.head(self.dropout(self.norm(pooled)))


def build_model(model_cfg: dict[str, Any], input_dim: int, lookback: int, horizon: int) -> nn.Module:
    name = str(model_cfg['name']).lower()
    if name == 'linear':
        return LinearForecaster(input_dim=input_dim, lookback=lookback, horizon=horizon)
    if name == 'lstm':
        return LSTMForecaster(input_dim=input_dim, horizon=horizon, hidden_size=int(model_cfg.get('hidden_size', 128)), num_layers=int(model_cfg.get('num_layers', 2)), dropout=float(model_cfg.get('dropout', 0.1)))
    if name == 'tcn':
        return TCNForecaster(input_dim=input_dim, horizon=horizon, hidden_size=int(model_cfg.get('hidden_size', 128)), num_layers=int(model_cfg.get('num_layers', 4)), kernel_size=int(model_cfg.get('kernel_size', 3)), dropout=float(model_cfg.get('dropout', 0.1)))
    if name == 'transformer':
        return TransformerForecaster(input_dim=input_dim, lookback=lookback, horizon=horizon, d_model=int(model_cfg.get('d_model', 128)), nhead=int(model_cfg.get('nhead', 4)), num_layers=int(model_cfg.get('num_layers', 3)), dim_feedforward=int(model_cfg.get('dim_feedforward', 256)), dropout=float(model_cfg.get('dropout', 0.1)), pooling=str(model_cfg.get('pooling', 'last')))
    raise ValueError(f'Unsupported model name: {name}')
