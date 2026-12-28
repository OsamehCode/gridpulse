<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:000000,100:1a1a1a&height=180&section=header&text=gridpulse&fontSize=48&fontColor=ffffff&animation=fadeIn" alt="gridpulse" width="100%" />

<a href="https://github.com/OsamehCode/gridpulse">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=20&duration=2600&pause=900&color=FFFFFF&center=true&vCenter=true&width=760&lines=Smart-grid+load+analytics+on+synthetic+data;Forecasting+baselines+%7C+anomaly+detection;Stdlib-first+pure+Python+%E2%80%94+zero+dependencies" alt="gridpulse — smart-grid load analytics on synthetic data" />
</a>

<br />

<img src="https://img.shields.io/badge/Python-3.11%2B-000000?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11+" />
<img src="https://img.shields.io/badge/License-MIT-1a1a1a?style=for-the-badge&logoColor=white" alt="MIT License" />
<img src="https://img.shields.io/badge/Dependencies-none-333333?style=for-the-badge" alt="No dependencies" />
<img src="https://img.shields.io/badge/Data-synthetic-555555?style=for-the-badge" alt="Synthetic data" />
<img src="https://img.shields.io/badge/Status-analytics%20demo-777777?style=for-the-badge" alt="Status: analytics demo" />

</div>

---

## Overview

**gridpulse** is a small, stdlib-first Python library for smart-grid load
analytics experiments. It generates **synthetic** hourly load time series —
daily and weekly seasonality, a linear trend, and seeded Gaussian noise —
and provides the analytics you would run on such a series: feature
extraction, simple forecasting baselines with holdout error metrics, and
z-score anomaly detection.

> **Synthetic data only.** Every series this package generates is simulated
> from a simple mathematical model. It contains no real grid measurements,
> and gridpulse makes no operational forecasting claims — it is an analytics
> demo/library for learning, prototyping, and benchmarking simple methods.

## Features

- **Synthetic load generation** — hourly series combining a daily cycle
  (afternoon peak with a morning/evening shoulder), a weekly cycle (weekend
  dip), a configurable linear trend, and seeded noise, so any run is fully
  reproducible from its seed.
- **Feature extraction** — trailing rolling mean/std, peak hour (by mean
  load per hour of day), load factor (mean ÷ peak), and hour-to-hour ramp
  rates with summary statistics.
- **Forecasting baselines** — naive, moving average, exponential smoothing,
  and linear-trend extrapolation, scored on a holdout window with
  **MAE / RMSE / MAPE**.
- **Anomaly detection** — rolling-window z-score detector (each point vs.
  the window before it) and a residual z-score detector for forecast errors.
- **CLI report** — one command prints features, holdout scores for all four
  methods, and detected anomalies for a synthetic series.
- **Zero runtime dependencies** — pure Python standard library, typed and
  documented, with a pytest suite covering hand-made and synthetic series.

## Quickstart

Requires Python 3.11+.

```bash
git clone https://github.com/OsamehCode/gridpulse.git
cd gridpulse
python -m pip install -e ".[dev]"

# CLI report on a synthetic 14-day series
python -m gridpulse --days 14 --seed 42
# ...or, after install, the console script:
gridpulse --days 14 --seed 42

# Library demo
python examples/demo.py

# Tests
python -m pytest
```

## Usage

```python
from gridpulse import (
    detect_anomalies,
    evaluate_holdout,
    generate_synthetic_load,
    summarize,
    values_of,
)

# Synthetic hourly series: 14 days, reproducible from the seed.
points = generate_synthetic_load(days=14, seed=42)
values = values_of(points)

features = summarize(points)
print(f"Mean load: {features.mean_mw:.2f} MW, peak hour {features.peak_hour:02d}:00")
print(f"Load factor: {features.load_factor:.3f}")

for method in ("naive", "moving_average", "exponential_smoothing", "linear_trend"):
    result = evaluate_holdout(values, horizon=24, method=method)
    print(f"{method:<24} MAE={result.mae:.2f} MW  MAPE={result.mape_percent:.2f}%")

anomalies = detect_anomalies(points, window=24, threshold=3.0)
print(f"Anomalies detected: {len(anomalies)}")
```

### CLI output

Real output of `python -m gridpulse --days 14 --seed 42` (synthetic data):

```text
gridpulse — smart-grid load analytics (SYNTHETIC data)
========================================================
Series        : 336 hourly points (14 days, seed=42, synthetic)
Mean load     : 103.70 MW
Min / max     : 66.70 / 132.47 MW
Std dev       : 15.08 MW
Load factor   : 0.783
Peak hour     : 12:00 (mean by hour of day)
Max ramp up   : +13.45 MW/h
Max ramp down : -20.02 MW/h
Mean |ramp|   : 4.51 MW/h

Holdout forecast evaluation (last 24 h held out):
  method                       MAE    RMSE   MAPE %
  naive                      14.49   16.51    14.64
  moving_average             11.72   14.08    12.88
  exponential_smoothing      11.97   14.12    13.04
  linear_trend               11.72   14.71    13.28

Anomalies (rolling window=24 h, |z| >= 3): 0

Note: all data above is synthetic, generated for analytics demonstration only.
```

The baselines are deliberately simple and none of them models seasonality,
so their holdout errors largely reflect the daily cycle — that is the point
of a baseline: any smarter method should beat these numbers first.

Useful CLI flags: `--days`, `--seed`, `--base-load`, `--trend-per-day`,
`--horizon`, `--window`, `--threshold`. See `python -m gridpulse --help`.

## How it works

| Module | Responsibility |
| --- | --- |
| `gridpulse.series` | Synthetic hourly generation (daily/weekly seasonality + trend + seeded noise) |
| `gridpulse.features` | Rolling mean/std, peak hour, load factor, ramp rates, summary |
| `gridpulse.forecast` | Naive / moving-average / exponential-smoothing / linear-trend forecasts, MAE/RMSE/MAPE, holdout evaluation |
| `gridpulse.anomaly` | Rolling-window and residual z-score anomaly detection |
| `gridpulse.cli` | Text report over a synthetic series (`python -m gridpulse`) |

## Project structure

```text
gridpulse/
├── src/gridpulse/
│   ├── __init__.py      # public API
│   ├── __main__.py      # python -m gridpulse
│   ├── series.py        # synthetic load generation
│   ├── features.py      # rolling stats, peak hour, load factor, ramps
│   ├── forecast.py      # forecasting baselines + error metrics
│   ├── anomaly.py       # z-score anomaly detection
│   └── cli.py           # CLI report
├── tests/               # pytest suite (hand-made + synthetic series)
├── examples/demo.py     # minimal library demo
├── .github/workflows/ci.yml
├── pyproject.toml
├── LICENSE
└── README.md
```

## Limitations

- All built-in data is synthetic and generated from a simple model; results
  say nothing about any real grid.
- Forecasting methods are transparent baselines, not operational forecasts;
  they do not model seasonality, weather, holidays, or calendar effects.
- Anomaly detection is univariate z-score based; strongly seasonal series
  may need deseasonalising before residuals are meaningful.

## Roadmap

- [ ] Seasonal-naive and Holt-Winters baselines for comparison
- [ ] Deseasonalised residual anomaly detection
- [ ] CSV import/export for user-supplied series
- [ ] Optional plotting extra (kept out of the stdlib-only core)
- [ ] Rolling-origin backtesting across multiple holdout windows

## Author

**Osameh Zabihizadeh** — Software Engineer at Vision Vanguard, Qeshm, Iran

- LinkedIn: [linkedin.com/in/osameh-zabihizadeh](https://www.linkedin.com/in/osameh-zabihizadeh)
- GitHub: [github.com/OsamehCode](https://github.com/OsamehCode)

## License

[MIT](LICENSE) © 2026 Osameh Zabihizadeh

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:1a1a1a,100:000000&height=110&section=footer&animation=fadeIn" alt="" width="100%" />

</div>
