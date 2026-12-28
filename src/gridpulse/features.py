"""Feature extraction for load time series."""

from __future__ import annotations

import statistics
from dataclasses import dataclass

from .series import LoadPoint, values_of

__all__ = [
    "LoadFeatures",
    "load_factor",
    "peak_hour",
    "ramp_rates",
    "rolling_mean",
    "rolling_std",
    "summarize",
]


def _require_non_empty(values: list[float], name: str = "values") -> None:
    if not values:
        raise ValueError(f"{name} must not be empty")


def _require_window(values: list[float], window: int) -> None:
    if window <= 0:
        raise ValueError("window must be positive")
    if window > len(values):
        raise ValueError("window must not exceed the length of values")


def rolling_mean(values: list[float], window: int) -> list[float | None]:
    """Trailing rolling mean, aligned with ``values``.

    The first ``window - 1`` entries are ``None`` because a full window
    is not yet available.
    """
    _require_non_empty(values)
    _require_window(values, window)
    result: list[float | None] = [None] * (window - 1)
    window_sum = sum(values[:window])
    result.append(window_sum / window)
    for index in range(window, len(values)):
        window_sum += values[index] - values[index - window]
        result.append(window_sum / window)
    return result


def rolling_std(values: list[float], window: int) -> list[float | None]:
    """Trailing rolling population standard deviation, aligned with ``values``.

    The first ``window - 1`` entries are ``None``. Population (not sample)
    deviation is used so a window of 1 yields ``0.0``.
    """
    _require_non_empty(values)
    _require_window(values, window)
    result: list[float | None] = [None] * (window - 1)
    for index in range(window - 1, len(values)):
        chunk = values[index - window + 1 : index + 1]
        result.append(statistics.pstdev(chunk))
    return result


def load_factor(values: list[float]) -> float:
    """Load factor: mean load divided by peak load, in ``(0, 1]``.

    A value near 1 means a flat profile; lower values mean peakier load.
    """
    _require_non_empty(values)
    peak = max(values)
    if peak <= 0:
        raise ValueError("peak load must be positive")
    return statistics.fmean(values) / peak


def ramp_rates(values: list[float]) -> list[float]:
    """Hour-to-hour changes: ``values[i] - values[i - 1]`` for ``i >= 1``."""
    _require_non_empty(values)
    return [values[i] - values[i - 1] for i in range(1, len(values))]


def peak_hour(points: list[LoadPoint]) -> int:
    """Hour of day (0-23) with the highest mean load across the series."""
    _require_non_empty(values_of(points), name="points")
    totals: dict[int, float] = {}
    counts: dict[int, int] = {}
    for point in points:
        hour = point.timestamp.hour
        totals[hour] = totals.get(hour, 0.0) + point.load_mw
        counts[hour] = counts.get(hour, 0) + 1
    return max(totals, key=lambda hour: totals[hour] / counts[hour])


@dataclass(frozen=True)
class LoadFeatures:
    """Summary features of a load series."""

    count: int
    mean_mw: float
    min_mw: float
    max_mw: float
    std_mw: float
    load_factor: float
    peak_hour: int
    max_ramp_up_mw: float
    max_ramp_down_mw: float
    mean_abs_ramp_mw: float


def summarize(points: list[LoadPoint]) -> LoadFeatures:
    """Compute summary features for a load series.

    Ramp statistics are ``0.0`` for a single-point series.
    """
    values = values_of(points)
    _require_non_empty(values, name="points")
    ramps = ramp_rates(values)
    return LoadFeatures(
        count=len(values),
        mean_mw=statistics.fmean(values),
        min_mw=min(values),
        max_mw=max(values),
        std_mw=statistics.pstdev(values),
        load_factor=load_factor(values),
        peak_hour=peak_hour(points),
        max_ramp_up_mw=max(ramps) if ramps else 0.0,
        max_ramp_down_mw=min(ramps) if ramps else 0.0,
        mean_abs_ramp_mw=(
            statistics.fmean(abs(ramp) for ramp in ramps) if ramps else 0.0
        ),
    )
