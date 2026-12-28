"""Synthetic hourly load time-series generation.

Every series produced here is synthetic: it is generated from a simple
mathematical model (daily and weekly seasonality, a linear trend, and
seeded Gaussian noise) and contains no real grid measurements.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from datetime import datetime, timedelta

__all__ = ["LoadPoint", "generate_synthetic_load", "values_of"]


@dataclass(frozen=True)
class LoadPoint:
    """One hourly load observation (synthetic, in megawatts)."""

    timestamp: datetime
    load_mw: float


def generate_synthetic_load(
    days: int = 14,
    *,
    base_load_mw: float = 100.0,
    trend_per_day_mw: float = 0.5,
    daily_amplitude_mw: float = 18.0,
    weekly_amplitude_mw: float = 10.0,
    noise_sigma_mw: float = 2.5,
    seed: int = 42,
    start: datetime | None = None,
) -> list[LoadPoint]:
    """Generate a synthetic hourly load series.

    The model combines:

    * a daily cycle peaking in the early afternoon, with a smaller
      second harmonic for a morning/evening shoulder;
    * a weekly cycle that lowers load at the weekend;
    * a linear trend of ``trend_per_day_mw`` megawatts per day;
    * Gaussian noise from a seeded RNG, so a given ``seed`` always
      reproduces the same series.

    Args:
        days: Number of days to generate (hourly points, ``days * 24``).
        base_load_mw: Mean load level before seasonality and trend.
        trend_per_day_mw: Linear trend added per elapsed day.
        daily_amplitude_mw: Amplitude of the daily cycle.
        weekly_amplitude_mw: Amplitude of the weekly cycle.
        noise_sigma_mw: Standard deviation of the Gaussian noise.
        seed: Seed for the noise RNG.
        start: Timestamp of the first point. Defaults to Monday
            2026-01-05 00:00 so weekly seasonality is easy to read.

    Returns:
        A list of :class:`LoadPoint` with strictly positive loads.

    Raises:
        ValueError: If ``days`` is not positive, ``base_load_mw`` is not
            positive, or ``noise_sigma_mw`` is negative.
    """
    if days <= 0:
        raise ValueError("days must be positive")
    if base_load_mw <= 0:
        raise ValueError("base_load_mw must be positive")
    if noise_sigma_mw < 0:
        raise ValueError("noise_sigma_mw must be non-negative")

    first = start if start is not None else datetime(2026, 1, 5)
    rng = random.Random(seed)
    points: list[LoadPoint] = []

    for hour_index in range(days * 24):
        timestamp = first + timedelta(hours=hour_index)
        hour = timestamp.hour
        elapsed_days = hour_index / 24.0

        # Daily cycle: main peak near 14:00, smaller shoulder harmonic.
        daily = daily_amplitude_mw * math.sin(
            2.0 * math.pi * (hour - 8) / 24.0
        ) + 0.35 * daily_amplitude_mw * math.sin(
            4.0 * math.pi * (hour - 7) / 24.0
        )
        # Weekly cycle: weekends sit below weekdays.
        weekly = -weekly_amplitude_mw if timestamp.weekday() >= 5 else 0.4 * weekly_amplitude_mw
        trend = trend_per_day_mw * elapsed_days
        noise = rng.gauss(0.0, noise_sigma_mw)

        load = base_load_mw + daily + weekly + trend + noise
        # Load cannot be negative; keep a small positive floor.
        points.append(LoadPoint(timestamp=timestamp, load_mw=max(1.0, load)))

    return points


def values_of(points: list[LoadPoint]) -> list[float]:
    """Return just the load values of a series, in order."""
    return [point.load_mw for point in points]
