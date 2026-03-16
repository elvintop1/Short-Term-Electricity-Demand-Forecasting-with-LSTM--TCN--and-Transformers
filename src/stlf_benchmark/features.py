from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd


def add_time_features(df: pd.DataFrame, timestamp_col: str) -> Tuple[pd.DataFrame, List[str]]:
    out = df.copy()
    ts = pd.to_datetime(out[timestamp_col])

    hour = ts.dt.hour.to_numpy()
    dow = ts.dt.dayofweek.to_numpy()
    month = (ts.dt.month - 1).to_numpy()
    day_of_year = (ts.dt.dayofyear - 1).to_numpy()

    out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    out["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    out["month_sin"] = np.sin(2 * np.pi * month / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * month / 12.0)
    out["doy_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)
    out["is_weekend"] = (ts.dt.dayofweek >= 5).astype(float)

    feature_cols = [
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "month_sin",
        "month_cos",
        "doy_sin",
        "doy_cos",
        "is_weekend",
    ]
    return out, feature_cols
