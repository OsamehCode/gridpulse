"""Tests for forecasting methods and error metrics."""

import pytest

from gridpulse import (
    evaluate_holdout,
    exponential_smoothing_forecast,
    generate_synthetic_load,
    linear_trend_forecast,
    mae,
    mape,
    moving_average_forecast,
    naive_forecast,
    rmse,
    values_of,
)


def test_metrics_hand_made() -> None:
    actual = [10.0, 20.0]
    predicted = [12.0, 18.0]
    assert mae(actual, predicted) == pytest.approx(2.0)
    assert rmse(actual, predicted) == pytest.approx(2.0)
    # |10-12|/10 = 20%, |20-18|/20 = 10% -> mean 15%.
    assert mape(actual, predicted) == pytest.approx(15.0)


def test_metrics_reject_mismatched_or_empty() -> None:
    with pytest.raises(ValueError):
        mae([1.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        rmse([], [])
    with pytest.raises(ValueError):
        mape([0.0, 0.0], [1.0, 1.0])


def test_mape_skips_zero_actuals() -> None:
    assert mape([0.0, 10.0], [5.0, 11.0]) == pytest.approx(10.0)


def test_constant_series_forecasts_are_exact() -> None:
    values = [50.0] * 48
    assert naive_forecast(values, 6) == [50.0] * 6
    assert moving_average_forecast(values, 6, window=24) == [50.0] * 6
    assert exponential_smoothing_forecast(values, 6, alpha=0.3) == [50.0] * 6
    assert linear_trend_forecast(values, 6) == [50.0] * 6


def test_moving_average_and_smoothing_levels() -> None:
    assert moving_average_forecast([10.0, 20.0, 30.0, 40.0], 2, window=2) == [
        35.0,
        35.0,
    ]
    # alpha=1 tracks the last value exactly.
    assert exponential_smoothing_forecast([10.0, 20.0, 30.0], 2, alpha=1.0) == [
        30.0,
        30.0,
    ]


def test_linear_trend_extrapolates_exactly() -> None:
    values = [100.0 + 2.0 * i for i in range(50)]
    forecast = linear_trend_forecast(values, 5)
    assert forecast == pytest.approx([200.0, 202.0, 204.0, 206.0, 208.0])


def test_linear_trend_clips_at_zero() -> None:
    values = [10.0 - float(i) for i in range(10)]  # 10, 9, ..., 1
    forecast = linear_trend_forecast(values, 5)
    assert forecast[0] == pytest.approx(0.0)
    assert all(value >= 0.0 for value in forecast)


def test_forecast_parameter_validation() -> None:
    with pytest.raises(ValueError):
        naive_forecast([], 3)
    with pytest.raises(ValueError):
        naive_forecast([1.0], 0)
    with pytest.raises(ValueError):
        moving_average_forecast([1.0, 2.0], 3, window=5)
    with pytest.raises(ValueError):
        exponential_smoothing_forecast([1.0, 2.0], 3, alpha=0.0)
    with pytest.raises(ValueError):
        exponential_smoothing_forecast([1.0, 2.0], 3, alpha=1.5)
    with pytest.raises(ValueError):
        linear_trend_forecast([1.0], 3)


def test_linear_trend_beats_naive_on_trend_data() -> None:
    values = [100.0 + 2.0 * i for i in range(120)]
    trend = evaluate_holdout(
        values, horizon=10, method="linear_trend", trend_window=48
    )
    naive = evaluate_holdout(values, horizon=10, method="naive")
    assert trend.mae < naive.mae
    assert trend.mae == pytest.approx(0.0, abs=1e-9)
    assert naive.mae > 10.0


def test_holdout_on_synthetic_series_within_bounds() -> None:
    values = values_of(generate_synthetic_load(days=14, seed=42))
    for method in (
        "naive",
        "moving_average",
        "exponential_smoothing",
        "linear_trend",
    ):
        result = evaluate_holdout(values, horizon=24, method=method)
        assert len(result.forecast) == 24
        assert len(result.actual) == 24
        assert result.actual == tuple(values[-24:])
        # Errors are finite and well below the ~100 MW load level.
        assert 0.0 <= result.mae < 60.0
        assert result.rmse >= result.mae
        assert 0.0 <= result.mape_percent < 60.0


def test_holdout_rejects_unknown_method_and_short_series() -> None:
    with pytest.raises(ValueError):
        evaluate_holdout([1.0, 2.0, 3.0], horizon=1, method="arima")
    with pytest.raises(ValueError):
        evaluate_holdout([1.0, 2.0], horizon=2, method="naive")
    with pytest.raises(ValueError):
        evaluate_holdout([1.0, 2.0, 3.0], horizon=0, method="naive")
