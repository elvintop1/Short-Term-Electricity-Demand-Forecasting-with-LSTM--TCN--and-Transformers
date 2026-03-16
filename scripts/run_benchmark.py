from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from stlf_benchmark.config import deep_update, load_yaml, save_yaml
from stlf_benchmark.trainer import run_experiment
from stlf_benchmark.utils import ensure_dir, save_json


def build_experiment_configs(cfg: dict) -> list[dict]:
    common = cfg['common']
    seeds = list(cfg.get('seeds', [42]))
    runs = []
    for model_entry in cfg['models']:
        for seed in seeds:
            run_cfg = deep_update(common, {'model': model_entry})
            run_cfg['seed'] = int(seed)
            run_cfg['experiment_name'] = f"{cfg['benchmark_name']}_{model_entry['name']}_seed{seed}"
            run_cfg['output_dir'] = str(Path(cfg['output_dir']) / 'runs' / f"{model_entry['name']}_seed{seed}")
            runs.append(run_cfg)
    return runs


def aggregate_results(all_runs: pd.DataFrame) -> pd.DataFrame:
    grouped = all_runs.groupby('model_name', as_index=False).agg(
        trainable_parameters_mean=('trainable_parameters', 'mean'),
        trainable_parameters_std=('trainable_parameters', 'std'),
        best_epoch_mean=('best_epoch', 'mean'),
        best_epoch_std=('best_epoch', 'std'),
        test_mae_mean=('test_mae', 'mean'),
        test_mae_std=('test_mae', 'std'),
        test_rmse_mean=('test_rmse', 'mean'),
        test_rmse_std=('test_rmse', 'std'),
        test_mape_mean=('test_mape', 'mean'),
        test_mape_std=('test_mape', 'std'),
        test_smape_mean=('test_smape', 'mean'),
        test_smape_std=('test_smape', 'std'),
        test_r2_mean=('test_r2', 'mean'),
        test_r2_std=('test_r2', 'std'),
    )
    return grouped.sort_values('test_rmse_mean').reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description='Run multi-model STLF benchmark.')
    parser.add_argument('--config', required=True, type=str)
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    out_dir = ensure_dir(cfg['output_dir'])
    save_yaml(cfg, out_dir / 'resolved_benchmark_config.yaml')

    rows = []
    for run_cfg in build_experiment_configs(cfg):
        metrics = run_experiment(run_cfg)
        rows.append({
            'experiment_name': metrics['experiment_name'],
            'seed': metrics['seed'],
            'model_name': metrics['model_name'],
            'trainable_parameters': metrics['trainable_parameters'],
            'best_epoch': metrics['best_epoch'],
            'test_mae': metrics['test_metrics']['mae'],
            'test_rmse': metrics['test_metrics']['rmse'],
            'test_mape': metrics['test_metrics']['mape'],
            'test_smape': metrics['test_metrics']['smape'],
            'test_r2': metrics['test_metrics']['r2'],
            'output_dir': metrics['output_dir'],
        })
    all_runs = pd.DataFrame(rows)
    all_runs.to_csv(out_dir / 'all_runs.csv', index=False)
    aggregate = aggregate_results(all_runs)
    aggregate.to_csv(out_dir / 'aggregate_results.csv', index=False)
    save_json({'rows': aggregate.to_dict(orient='records')}, out_dir / 'aggregate_results.json')
    (out_dir / 'results_table.tex').write_text(aggregate.round(4).to_latex(index=False), encoding='utf-8')
    print(aggregate)


if __name__ == '__main__':
    main()
