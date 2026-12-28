"""Tests for synthetic generation and feature extraction."""

from datetime import datetime, timedelta

import pytest

from gridpulse import (
    LoadPoint,
    generate_synthetic_load,
    load_factor,
    peak_hour,
    ramp_rates,
    rolling_mean,
    rolling_std,
    summarize,
    values_of,
)


def make_points(values: list[float], start_hour: int = 0) -> list[LoadPoint]:
    start = datetime(2026, 1, 5, start_hour)
    return [
        LoadPoint(timestamp=start + timedelta(hours=i), load_mw=value)
        for i, value in enumerate(values)
    ]


def test_generation_length_and_positivity() -> None:
    points = generate_synthetic_load(days=7, seed=1)
    assert len(points) == 7 * 24
    assert all(point.load_mw > 0 for point in points)
    assert points[1].timestamp - points[0].timestamp == timedelta(hours=1)


def test_generation_is_deterministic_per_seed() -> None:
    first = values_of(generate_synthetic_load(days=3, seed=42))
    second = values_of(generate_synthetic_load(days=3, seed=42))
    other = values_of(generate_synthetic_load(days=3, seed=43))
    assert first == second
    assert first != other


def test_generation_trend_raises_later_load() -> None:
    points = generate_synthetic_load(
        days=14, trend_per_day_mw=5.0, noise_sigma_mw=0.0, seed=0
    )
    values = values_of(points)
    first_week_mean = sum(values[: 7 * 24]) / (7 * 24)
    second_week_mean = sum(values[7 * 24 :]) / (7 * 24)
    # 7 extra days of trend at 5 MW/day, same weekly pattern.
    assert second_week_mean - first_week_mean == pytest.approx(35.0, abs=0.01)


def test_generation_weekend_below_weekday() -> None:
    # Starts Monday 2026-01-05; with no trend/noise the weekend dip shows.
    points = generate_synthetic_load(
        days=7, trend_per_day_mw=0.0, noise_sigma_mw=0.0, seed=0
    )
    weekday = [p.load_mw for p in points if p.timestamp.weekday() < 5]
    weekend = [p.load_mw for p in points if p.timestamp.weekday() >= 5]
    assert sum(weekend) / len(weekend) < sum(weekday) / len(weekday)


def test_generation_rejects_invalid_parameters() -> None:
    with pytest.raises(ValueError):
        generate_synthetic_load(days=0)
    with pytest.raises(ValueError):
        generate_synthetic_load(base_load_mw=0.0)
    with pytest.raises(ValueError):
        generate_synthetic_load(noise_sigma_mw=-1.0)


def test_rolling_mean_hand_made() -> None:
    assert rolling_mean([10.0, 20.0, 30.0, 40.0], window=2) == [
        None,
        15.0,
        25.0,
        35.0,
    ]
    assert rolling_mean([5.0, 5.0, 5.0], window=3) == [None, None, 5.0]


def test_rolling_std_hand_made() -> None:
    # Population std of [10, 20] is 5.0.
    assert rolling_std([10.0, 20.0, 30.0], window=2) == [None, 5.0, 5.0]
    assert rolling_std([7.0, 7.0], window=1) == [0.0, 0.0]


def test_rolling_rejects_bad_window() -> None:
    with pytest.raises(ValueError):
        rolling_mean([1.0, 2.0], window=0)
    with pytest.raises(ValueError):
        rolling_std([1.0, 2.0], window=3)
    with pytest.raises(ValueError):
        rolling_mean([], window=1)


def test_load_factor_and_ramps_hand_made() -> None:
    values = [10.0, 20.0, 30.0, 40.0]
    assert load_factor(values) == pytest.approx(25.0 / 40.0)
    assert ramp_rates(values) == [10.0, 10.0, 10.0]
    assert ramp_rates([42.0]) == []
    with pytest.raises(ValueError):
        load_factor([])


def test_peak_hour_and_summarize_hand_made() -> None:
    # Hours 0..3 on day one, then hour 0 again the next day.
    points = make_points([10.0, 20.0, 90.0, 40.0]) + [
        LoadPoint(timestamp=datetime(2026, 1, 6, 0), load_mw=30.0)
    ]
    assert peak_hour(points) == 2

    features = summarize(make_points([10.0, 20.0, 30.0, 40.0]))
    assert features.count == 4
    assert features.mean_mw == pytest.approx(25.0)
    assert features.min_mw == 10.0
    assert features.max_mw == 40.0
    assert features.load_factor == pytest.approx(0.625)
    assert features.peak_hour == 3
    assert features.max_ramp_up_mw == 10.0
    assert features.max_ramp_down_mw == 10.0
    assert features.mean_abs_ramp_mw == 10.0


def test_summarize_synthetic_series() -> None:
    features = summarize(generate_synthetic_load(days=14, seed=42))
    assert features.count == 14 * 24
    assert 0.0 < features.load_factor <= 1.0
    assert 0 <= features.peak_hour <= 23
    assert features.min_mw < features.mean_mw < features.max_mw
