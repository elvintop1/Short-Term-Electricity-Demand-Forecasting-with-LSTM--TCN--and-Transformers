from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from stlf_benchmark.config import load_yaml
from stlf_benchmark.trainer import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description='Train a short-term load forecasting model.')
    parser.add_argument('--config', required=True, type=str)
    args = parser.parse_args()
    config = load_yaml(args.config)
    run_experiment(config)


if __name__ == '__main__':
    main()
