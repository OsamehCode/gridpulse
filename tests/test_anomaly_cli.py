"""Tests for anomaly detection and the CLI report."""

from datetime import datetime, timedelta

import pytest

from gridpulse import (
    LoadPoint,
    detect_anomalies,
    detect_residual_anomalies,
    generate_synthetic_load,
)
from gridpulse.cli import build_report, main


def make_points(values: list[float]) -> list[LoadPoint]:
    start = datetime(2026, 1, 5)
    return [
        LoadPoint(timestamp=start + timedelta(hours=i), load_mw=value)
        for i, value in enumerate(values)
    ]


def test_injected_spike_is_detected() -> None:
    values = [100.0 + (i % 3) for i in range(72)]
    spike_index = 60
    values[spike_index] = 180.0
    anomalies = detect_anomalies(make_points(values), window=24, threshold=3.0)
    assert [anomaly.index for anomaly in anomalies] == [spike_index]
    anomaly = anomalies[0]
    assert anomaly.value == 180.0
    assert anomaly.z_score > 3.0
    assert anomaly.timestamp == datetime(2026, 1, 5) + timedelta(hours=spike_index)


def test_injected_drop_is_detected() -> None:
    values = [100.0 + (i % 3) for i in range(72)]
    values[50] = 40.0
    anomalies = detect_anomalies(make_points(values), window=24, threshold=3.0)
    assert [anomaly.index for anomaly in anomalies] == [50]
    assert anomalies[0].z_score < -3.0


def test_calm_series_has_no_anomalies() -> None:
    values = [100.0 + (i % 3) for i in range(72)]
    assert detect_anomalies(make_points(values), window=24, threshold=3.0) == []


def test_anomaly_parameter_validation() -> None:
    points = make_points([100.0] * 10)
    with pytest.raises(ValueError):
        detect_anomalies(points, window=0)
    with pytest.raises(ValueError):
        detect_anomalies(points, window=4, min_history=5)
    with pytest.raises(ValueError):
        detect_anomalies(points, threshold=0.0)


def test_residual_anomaly_detection() -> None:
    actual = [100.0] * 40
    predicted = [100.0] * 40
    actual[25] = 160.0
    anomalies = detect_residual_anomalies(actual, predicted, threshold=3.0)
    assert [anomaly.index for anomaly in anomalies] == [25]
    assert anomalies[0].expected == 100.0
    assert anomalies[0].timestamp is None


def test_residual_anomalies_none_when_residuals_constant() -> None:
    assert detect_residual_anomalies([1.0, 2.0], [1.0, 2.0]) == []
    with pytest.raises(ValueError):
        detect_residual_anomalies([1.0], [1.0, 2.0])


def test_synthetic_series_anomaly_scan_runs() -> None:
    points = generate_synthetic_load(days=14, seed=42)
    anomalies = detect_anomalies(points, window=24, threshold=3.0)
    assert all(abs(anomaly.z_score) >= 3.0 for anomaly in anomalies)
    assert all(0 <= anomaly.index < len(points) for anomaly in anomalies)


def test_cli_report_labels_synthetic_and_shows_metrics() -> None:
    report = build_report(days=14, seed=42, horizon=24)
    assert "SYNTHETIC" in report
    assert "Load factor" in report
    assert "Peak hour" in report
    for method in ("naive", "moving_average", "exponential_smoothing", "linear_trend"):
        assert method in report
    assert "Anomalies" in report


def test_cli_main_smoke(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--days", "7", "--seed", "7", "--horizon", "12"]) == 0
    output = capsys.readouterr().out
    assert "gridpulse" in output
    assert "SYNTHETIC" in output
    assert "MAE" in output
