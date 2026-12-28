"""Minimal library demo on a synthetic series.

Run from the repository root after ``pip install -e .``:

    python examples/demo.py
"""

from gridpulse import (
    detect_anomalies,
    evaluate_holdout,
    generate_synthetic_load,
    summarize,
    values_of,
)


def main() -> None:
    """Generate a synthetic series and print features, scores, anomalies."""
    points = generate_synthetic_load(days=14, seed=42)  # synthetic data
    values = values_of(points)
    features = summarize(points)

    print(f"Synthetic series: {features.count} hourly points")
    print(f"Mean load: {features.mean_mw:.2f} MW, peak hour {features.peak_hour:02d}:00")
    print(f"Load factor: {features.load_factor:.3f}")

    for method in ("naive", "moving_average", "exponential_smoothing", "linear_trend"):
        result = evaluate_holdout(values, horizon=24, method=method)
        print(
            f"{method:<24} MAE={result.mae:.2f} MW  "
            f"RMSE={result.rmse:.2f} MW  MAPE={result.mape_percent:.2f}%"
        )

    anomalies = detect_anomalies(points, window=24, threshold=3.0)
    print(f"Anomalies detected: {len(anomalies)}")


if __name__ == "__main__":
    main()
