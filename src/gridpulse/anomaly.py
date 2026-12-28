"""Anomaly detection via z-scores.

Two complementary detectors are provided: a rolling-window detector that
compares each point with the points immediately before it, and a residual
detector that flags points whose forecast residual is an outlier.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from datetime import datetime

from .series import LoadPoint, values_of

__all__ = ["Anomaly", "detect_anomalies", "detect_residual_anomalies"]


@dataclass(frozen=True)
class Anomaly:
    """A flagged point: where it is, what was seen, and how extreme it was."""

    index: int
    timestamp: datetime | None
    value: float
    expected: float
    z_score: float


def detect_anomalies(
    points: list[LoadPoint],
    *,
    window: int = 24,
    threshold: float = 3.0,
    min_history: int | None = None,
) -> list[Anomaly]:
    """Flag points far from their trailing rolling window.

    For each point, the mean and population standard deviation of the
    previous ``window`` points form the expectation; the point is flagged
    when ``|z| >= threshold``. Points with fewer than ``min_history``
    predecessors (by default a full ``window``, so a partial window at
    the start of the series cannot produce spurious flags), or with a
    zero-variance history window, are skipped.

    Raises:
        ValueError: If ``window`` or ``min_history`` is not positive,
            ``min_history`` exceeds ``window``, or ``threshold`` is not
            positive.
    """
    if window <= 0:
        raise ValueError("window must be positive")
    required_history = window if min_history is None else min_history
    if required_history <= 0:
        raise ValueError("min_history must be positive")
    if required_history > window:
        raise ValueError("min_history must not exceed window")
    if threshold <= 0:
        raise ValueError("threshold must be positive")

    values = values_of(points)
    anomalies: list[Anomaly] = []
    for index, value in enumerate(values):
        history = values[max(0, index - window) : index]
        if len(history) < required_history:
            continue
        expected = statistics.fmean(history)
        deviation = statistics.pstdev(history)
        if deviation == 0.0:
            continue
        z_score = (value - expected) / deviation
        if abs(z_score) >= threshold:
            anomalies.append(
                Anomaly(
                    index=index,
                    timestamp=points[index].timestamp,
                    value=value,
                    expected=expected,
                    z_score=z_score,
                )
            )
    return anomalies


def detect_residual_anomalies(
    actual: list[float],
    predicted: list[float],
    *,
    threshold: float = 3.0,
) -> list[Anomaly]:
    """Flag points whose residual ``actual - predicted`` is a z-score outlier.

    Residuals are standardised by their own mean and population standard
    deviation. If all residuals are identical, nothing is flagged.
    Timestamps are ``None`` because plain value lists carry none.
    """
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    if not actual or len(actual) != len(predicted):
        raise ValueError("actual and predicted must be non-empty and equal length")

    residuals = [a - p for a, p in zip(actual, predicted, strict=True)]
    mean_residual = statistics.fmean(residuals)
    deviation = statistics.pstdev(residuals)
    if deviation == 0.0:
        return []

    anomalies: list[Anomaly] = []
    for index, residual in enumerate(residuals):
        z_score = (residual - mean_residual) / deviation
        if abs(z_score) >= threshold:
            anomalies.append(
                Anomaly(
                    index=index,
                    timestamp=None,
                    value=actual[index],
                    expected=predicted[index],
                    z_score=z_score,
                )
            )
    return anomalies
