from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description='Plot benchmark metric.')
    parser.add_argument('--csv', required=True, type=str)
    parser.add_argument('--metric', default='test_rmse_mean', type=str)
    parser.add_argument('--out', required=True, type=str)
    args = parser.parse_args()
    df = pd.read_csv(args.csv)
    if args.metric not in df.columns:
        raise KeyError(f'Metric not found: {args.metric}')
    plt.figure(figsize=(8, 4.5))
    plt.bar(df['model_name'], df[args.metric])
    plt.xlabel('Model')
    plt.ylabel(args.metric)
    plt.title(f'Benchmark comparison: {args.metric}')
    plt.tight_layout()
    plt.savefig(Path(args.out), dpi=150)
    plt.close()


if __name__ == '__main__':
    main()
