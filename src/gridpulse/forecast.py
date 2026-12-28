"""Simple forecasting methods and holdout error metrics.

Three deliberately simple, transparent methods are provided — moving
average, exponential smoothing, and linear-trend extrapolation — plus a
naive baseline. They are baselines for analytics experiments, not
operational grid forecasts.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass

__all__ = [
    "ForecastEvaluation",
    "evaluate_holdout",
    "exponential_smoothing_forecast",
    "linear_trend_forecast",
    "mae",
    "mape",
    "moving_average_forecast",
    "naive_forecast",
    "rmse",
]


def _require_history(values: list[float], horizon: int) -> None:
    if not values:
        raise ValueError("values must not be empty")
    if horizon <= 0:
        raise ValueError("horizon must be positive")


def naive_forecast(values: list[float], horizon: int) -> list[float]:
    """Repeat the last observed value for every step of the horizon."""
    _require_history(values, horizon)
    return [values[-1]] * horizon


def moving_average_forecast(
    values: list[float], horizon: int, *, window: int = 24
) -> list[float]:
    """Forecast the mean of the last ``window`` values, held flat."""
    _require_history(values, horizon)
    if window <= 0:
        raise ValueError("window must be positive")
    if window > len(values):
        raise ValueError("window must not exceed the length of values")
    level = statistics.fmean(values[-window:])
    return [level] * horizon


def exponential_smoothing_forecast(
    values: list[float], horizon: int, *, alpha: float = 0.3
) -> list[float]:
    """Simple exponential smoothing forecast, held flat at the final level.

    ``alpha`` in ``(0, 1]`` controls how fast older observations decay;
    higher values weight recent observations more.
    """
    _require_history(values, horizon)
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must be in (0, 1]")
    level = values[0]
    for value in values[1:]:
        level = alpha * value + (1.0 - alpha) * level
    return [level] * horizon


def linear_trend_forecast(
    values: list[float], horizon: int, *, window: int | None = None
) -> list[float]:
    """Least-squares linear trend fitted on recent values, extrapolated.

    Args:
        values: Observed history.
        horizon: Number of future steps to forecast.
        window: Fit only the last ``window`` values; ``None`` uses all.

    Forecasts are clipped at zero, since load cannot be negative.
    """
    _require_history(values, horizon)
    if window is not None:
        if window < 2:
            raise ValueError("window must be at least 2 to fit a trend")
        if window > len(values):
            raise ValueError("window must not exceed the length of values")
        history = values[-window:]
    else:
        if len(values) < 2:
            raise ValueError("at least 2 values are required to fit a trend")
        history = values

    count = len(history)
    mean_x = (count - 1) / 2.0
    mean_y = statistics.fmean(history)
    denominator = sum((x - mean_x) ** 2 for x in range(count))
    slope = (
        sum((x - mean_x) * (y - mean_y) for x, y in enumerate(history))
        / denominator
    )
    intercept = mean_y - slope * mean_x
    return [
        max(0.0, intercept + slope * (count + step)) for step in range(horizon)
    ]


def _require_paired(actual: list[float], predicted: list[float]) -> None:
    if not actual or not predicted:
        raise ValueError("actual and predicted must not be empty")
    if len(actual) != len(predicted):
        raise ValueError("actual and predicted must have the same length")


def mae(actual: list[float], predicted: list[float]) -> float:
    """Mean absolute error."""
    _require_paired(actual, predicted)
    return statistics.fmean(
        abs(a - p) for a, p in zip(actual, predicted, strict=True)
    )


def rmse(actual: list[float], predicted: list[float]) -> float:
    """Root mean squared error."""
    _require_paired(actual, predicted)
    return math.sqrt(
        statistics.fmean(
            (a - p) ** 2 for a, p in zip(actual, predicted, strict=True)
        )
    )


def mape(actual: list[float], predicted: list[float]) -> float:
    """Mean absolute percentage error, in percent.

    Entries whose actual value is zero are skipped; if every actual
    value is zero, ``ValueError`` is raised.
    """
    _require_paired(actual, predicted)
    terms = [
        abs(a - p) / abs(a) * 100.0
        for a, p in zip(actual, predicted, strict=True)
        if a != 0
    ]
    if not terms:
        raise ValueError("MAPE is undefined when every actual value is zero")
    return statistics.fmean(terms)


@dataclass(frozen=True)
class ForecastEvaluation:
    """Holdout evaluation of one forecasting method."""

    method: str
    forecast: tuple[float, ...]
    actual: tuple[float, ...]
    mae: float
    rmse: float
    mape_percent: float


_METHODS = ("naive", "moving_average", "exponential_smoothing", "linear_trend")


def evaluate_holdout(
    values: list[float],
    horizon: int,
    method: str = "linear_trend",
    *,
    window: int = 24,
    trend_window: int | None = None,
    alpha: float = 0.3,
) -> ForecastEvaluation:
    """Train on all but the last ``horizon`` values and score the holdout.

    Args:
        values: Full series; the last ``horizon`` points are held out.
        horizon: Holdout length and forecast horizon.
        method: One of ``"naive"``, ``"moving_average"``,
            ``"exponential_smoothing"``, ``"linear_trend"``.
        window: Window for the moving-average method, capped at the
            training length.
        trend_window: Fit window for the linear-trend method. ``None``
            (the default) fits up to the last 72 points (three days of
            hourly data), so a single day's seasonal slope does not
            dominate the trend. Capped at the training length.
        alpha: Smoothing factor for exponential smoothing.

    Raises:
        ValueError: For an unknown method, a non-positive horizon, or a
            series too short to leave a training set.
    """
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}, got {method!r}")
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    if len(values) <= horizon:
        raise ValueError("values must be longer than the holdout horizon")

    train = values[:-horizon]
    actual = values[-horizon:]

    if method == "naive":
        forecast = naive_forecast(train, horizon)
    elif method == "moving_average":
        forecast = moving_average_forecast(
            train, horizon, window=min(window, len(train))
        )
    elif method == "exponential_smoothing":
        forecast = exponential_smoothing_forecast(train, horizon, alpha=alpha)
    else:
        fit_window = 72 if trend_window is None else trend_window
        forecast = linear_trend_forecast(
            train, horizon, window=min(fit_window, len(train))
        )

    return ForecastEvaluation(
        method=method,
        forecast=tuple(forecast),
        actual=tuple(actual),
        mae=mae(actual, forecast),
        rmse=rmse(actual, forecast),
        mape_percent=mape(actual, forecast),
    )
