from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description='Generate a synthetic hourly electricity-demand dataset.')
    parser.add_argument('--output', required=True, type=str)
    parser.add_argument('--start', default='2023-01-01', type=str)
    parser.add_argument('--end', default='2025-01-01', type=str)
    parser.add_argument('--seed', default=42, type=int)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    ts = pd.date_range(start=args.start, end=args.end, freq='h', inclusive='left')
    hour = ts.hour.to_numpy()
    dow = ts.dayofweek.to_numpy()
    doy = ts.dayofyear.to_numpy()

    temperature_c = 26.0 + 7.0 * np.sin(2 * np.pi * (doy - 30) / 365.25) + 2.5 * np.sin(2 * np.pi * (hour - 14) / 24.0) + rng.normal(0.0, 1.2, size=len(ts))
    humidity_pct = np.clip(72.0 - 0.45 * temperature_c + rng.normal(0.0, 4.0, size=len(ts)), 25.0, 98.0)
    morning_peak = 60.0 * np.exp(-((hour - 9.0) ** 2) / (2 * 3.0 ** 2))
    evening_peak = 120.0 * np.exp(-((hour - 19.0) ** 2) / (2 * 3.5 ** 2))
    night_valley = -40.0 * np.exp(-((hour - 3.0) ** 2) / (2 * 2.5 ** 2))
    daily_pattern = morning_peak + evening_peak + night_valley
    weekday_effect = np.where(dow < 5, 55.0, -25.0)
    annual_pattern = 45.0 * np.cos(2 * np.pi * (doy - 200) / 365.25)
    cooling_load = 9.0 * np.maximum(temperature_c - 25.0, 0.0)
    heating_load = 4.5 * np.maximum(18.0 - temperature_c, 0.0)
    mild_trend = np.linspace(0.0, 18.0, len(ts))
    noise = rng.normal(0.0, 12.0, size=len(ts))
    load_mw = np.clip(760.0 + daily_pattern + weekday_effect + annual_pattern + cooling_load + heating_load + mild_trend + noise, 350.0, None)

    df = pd.DataFrame({'timestamp': ts, 'load_mw': load_mw.round(3), 'temperature_c': temperature_c.round(3), 'humidity_pct': humidity_pct.round(3)})
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f'Wrote {len(df)} rows to {output_path}')


if __name__ == '__main__':
    main()
