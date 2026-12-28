"""Command-line report on a synthetic load series.

Usage:
    gridpulse [--days N] [--seed N] [--horizon N] [--threshold Z]
    python -m gridpulse [--days N] [--seed N] [--horizon N]

The report is computed entirely on synthetic data generated in-process;
no real grid data is read and no operational claim is made.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from .anomaly import detect_anomalies
from .features import summarize
from .forecast import evaluate_holdout
from .series import generate_synthetic_load, values_of

__all__ = ["build_report", "main"]

_METHODS = ("naive", "moving_average", "exponential_smoothing", "linear_trend")


def build_report(
    *,
    days: int = 14,
    seed: int = 42,
    base_load_mw: float = 100.0,
    trend_per_day_mw: float = 0.5,
    horizon: int = 24,
    window: int = 24,
    threshold: float = 3.0,
) -> str:
    """Build the full text report for a synthetic series."""
    points = generate_synthetic_load(
        days,
        base_load_mw=base_load_mw,
        trend_per_day_mw=trend_per_day_mw,
        seed=seed,
    )
    values = values_of(points)
    features = summarize(points)
    anomalies = detect_anomalies(points, window=window, threshold=threshold)

    lines = [
        "gridpulse — smart-grid load analytics (SYNTHETIC data)",
        "=" * 56,
        f"Series        : {features.count} hourly points "
        f"({days} days, seed={seed}, synthetic)",
        f"Mean load     : {features.mean_mw:.2f} MW",
        f"Min / max     : {features.min_mw:.2f} / {features.max_mw:.2f} MW",
        f"Std dev       : {features.std_mw:.2f} MW",
        f"Load factor   : {features.load_factor:.3f}",
        f"Peak hour     : {features.peak_hour:02d}:00 (mean by hour of day)",
        f"Max ramp up   : {features.max_ramp_up_mw:+.2f} MW/h",
        f"Max ramp down : {features.max_ramp_down_mw:+.2f} MW/h",
        f"Mean |ramp|   : {features.mean_abs_ramp_mw:.2f} MW/h",
        "",
        f"Holdout forecast evaluation (last {horizon} h held out):",
        f"  {'method':<24}{'MAE':>8}{'RMSE':>8}{'MAPE %':>9}",
    ]
    for method in _METHODS:
        result = evaluate_holdout(values, horizon, method, window=window)
        lines.append(
            f"  {method:<24}{result.mae:>8.2f}{result.rmse:>8.2f}"
            f"{result.mape_percent:>9.2f}"
        )

    lines.append("")
    lines.append(
        f"Anomalies (rolling window={window} h, |z| >= {threshold:g}): "
        f"{len(anomalies)}"
    )
    for anomaly in anomalies[:10]:
        stamp = (
            anomaly.timestamp.isoformat(timespec="minutes")
            if anomaly.timestamp is not None
            else f"index {anomaly.index}"
        )
        lines.append(
            f"  {stamp}  load={anomaly.value:.2f} MW  "
            f"expected={anomaly.expected:.2f} MW  z={anomaly.z_score:+.2f}"
        )
    if len(anomalies) > 10:
        lines.append(f"  ... and {len(anomalies) - 10} more")

    lines.append("")
    lines.append(
        "Note: all data above is synthetic, generated for analytics "
        "demonstration only."
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point. Returns a process exit code."""
    parser = argparse.ArgumentParser(
        prog="gridpulse",
        description=(
            "Smart-grid load analytics report on a synthetic series "
            "(no real grid data)."
        ),
    )
    parser.add_argument("--days", type=int, default=14, help="days to generate")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed")
    parser.add_argument(
        "--base-load", type=float, default=100.0, help="base load in MW"
    )
    parser.add_argument(
        "--trend-per-day",
        type=float,
        default=0.5,
        help="linear trend in MW per day",
    )
    parser.add_argument(
        "--horizon", type=int, default=24, help="holdout forecast horizon (hours)"
    )
    parser.add_argument(
        "--window", type=int, default=24, help="rolling/forecast window (hours)"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=3.0,
        help="anomaly z-score threshold",
    )
    args = parser.parse_args(argv)

    try:
        report = build_report(
            days=args.days,
            seed=args.seed,
            base_load_mw=args.base_load,
            trend_per_day_mw=args.trend_per_day,
            horizon=args.horizon,
            window=args.window,
            threshold=args.threshold,
        )
    except ValueError as error:
        parser.error(str(error))
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
