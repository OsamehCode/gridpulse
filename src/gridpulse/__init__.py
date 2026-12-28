"""gridpulse — smart-grid load analytics on synthetic data.

A small, stdlib-only library for generating synthetic hourly load
series, extracting load features, benchmarking simple forecasting
methods, and detecting anomalies. All data handled by the built-in
generator is synthetic; this is an analytics demo/library, not an
operational grid tool.
"""

from .anomaly import Anomaly, detect_anomalies, detect_residual_anomalies
from .features import (
    LoadFeatures,
    load_factor,
    peak_hour,
    ramp_rates,
    rolling_mean,
    rolling_std,
    summarize,
)
from .forecast import (
    ForecastEvaluation,
    evaluate_holdout,
    exponential_smoothing_forecast,
    linear_trend_forecast,
    mae,
    mape,
    moving_average_forecast,
    naive_forecast,
    rmse,
)
from .series import LoadPoint, generate_synthetic_load, values_of

__version__ = "0.1.0"

__all__ = [
    "Anomaly",
    "ForecastEvaluation",
    "LoadFeatures",
    "LoadPoint",
    "__version__",
    "detect_anomalies",
    "detect_residual_anomalies",
    "evaluate_holdout",
    "exponential_smoothing_forecast",
    "generate_synthetic_load",
    "linear_trend_forecast",
    "load_factor",
    "mae",
    "mape",
    "moving_average_forecast",
    "naive_forecast",
    "peak_hour",
    "ramp_rates",
    "rmse",
    "rolling_mean",
    "rolling_std",
    "summarize",
    "values_of",
]
