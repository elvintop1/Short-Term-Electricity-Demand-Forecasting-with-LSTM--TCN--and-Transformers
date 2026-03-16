# Short-Term Electricity Demand Forecasting with LSTM, TCN, and Transformers

Full research-style source code for an empirical study on **short-term load forecasting (STLF)** using **LSTM**, **TCN**, and **Transformer** models.

The codebase is designed for:
- reproducible benchmarking on hourly electricity demand data
- chronological train/validation/test splits without target leakage
- automatic logging of **MAE**, **RMSE**, **MAPE**, **sMAPE**, and **R²**
- export of benchmark summaries to **CSV** and **LaTeX**
- quick experimentation on a provided **synthetic hourly dataset** that can later be replaced with a real dataset

## Project structure

```text
stlf_electricity_benchmark_full_source/
├── configs/
│   ├── benchmark_hourly.yaml
│   ├── lstm_hourly.yaml
│   ├── tcn_hourly.yaml
│   └── transformer_hourly.yaml
├── data/
│   └── sample_energy_hourly.csv
├── scripts/
│   ├── export_latex_table.py
│   ├── generate_synthetic_dataset.py
│   ├── plot_results.py
│   ├── run_benchmark.py
│   └── train.py
├── src/stlf_benchmark/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── features.py
│   ├── metrics.py
│   ├── models.py
│   ├── trainer.py
│   └── utils.py
├── pyproject.toml
└── requirements.txt
```

## Environment setup

```bash
python -m venv .venv
source .venv/bin/activate      # Linux / macOS
pip install -U pip setuptools wheel
pip install -r requirements.txt
pip install -e .
```

## Synthetic dataset

A synthetic hourly dataset is already included at `data/sample_energy_hourly.csv`.

To regenerate it:

```bash
python scripts/generate_synthetic_dataset.py   --output data/sample_energy_hourly.csv   --start 2023-01-01   --end 2025-01-01   --seed 42
```

## Single-run training

```bash
python scripts/train.py --config configs/lstm_hourly.yaml
python scripts/train.py --config configs/tcn_hourly.yaml
python scripts/train.py --config configs/transformer_hourly.yaml
```

Each run creates an output folder containing:
- `metrics.json`
- `history.csv`
- `per_horizon_metrics.csv`
- `predictions.csv`
- `learning_curves.png`
- `one_step_forecast.png`
- `last_window_forecast.png`
- `best_model.pt`
- `resolved_config.yaml`

## Full benchmark across models / seeds

```bash
python scripts/run_benchmark.py --config configs/benchmark_hourly.yaml
```

This will run a benchmark for `linear`, `lstm`, `tcn`, and `transformer` across the configured random seeds.

Benchmark outputs:
- `all_runs.csv`
- `aggregate_results.csv`
- `aggregate_results.json`
- `results_table.tex`

## Plotting benchmark summaries

```bash
python scripts/plot_results.py   --csv outputs/benchmark_hourly/aggregate_results.csv   --metric test_rmse_mean   --out outputs/benchmark_hourly/benchmark_rmse.png
```

## Expected CSV schema for a real dataset

At minimum:

```text
timestamp,load_mw
2024-01-01 00:00:00,812.3
2024-01-01 01:00:00,795.1
```

Optional exogenous features are supported, for example:

```text
timestamp,load_mw,temperature_c,humidity_pct
2024-01-01 00:00:00,812.3,26.2,71.4
```

Update `base_feature_cols` in your YAML config when using a real dataset.
