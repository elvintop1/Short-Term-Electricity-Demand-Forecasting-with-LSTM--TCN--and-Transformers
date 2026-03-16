from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description='Export benchmark CSV to LaTeX table.')
    parser.add_argument('--csv', required=True, type=str)
    parser.add_argument('--out', required=True, type=str)
    args = parser.parse_args()
    df = pd.read_csv(args.csv)
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].round(4)
    Path(args.out).write_text(df.to_latex(index=False), encoding='utf-8')


if __name__ == '__main__':
    main()
