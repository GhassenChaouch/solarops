"""Tests for solarops.monitoring.soiling (synthetic data, no network)."""

import numpy as np
import pandas as pd

from monitoring_data import SITE, healthy
from solarops.monitoring.signals import daily_signal
from solarops.monitoring.soiling import dry_periods, estimate_rate, inject_rain_soiling


def rain_every(days: int, every: int) -> pd.Series:
    index = pd.date_range("2024-01-01", periods=days, freq="D")
    rain = pd.Series(0.0, index=index)
    rain.iloc[every::every] = 20.0
    return rain


def test_dry_periods_are_split_by_washing_rain() -> None:
    rain = pd.Series(0.0, index=pd.date_range("2024-01-01", periods=60, freq="D"))
    rain["2024-01-21"] = 10.0  # washes
    rain["2024-02-05"] = 2.0  # too light
    periods = dry_periods(rain, reset_mm=5, min_days=14)
    assert periods == [
        (pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-20")),
        (pd.Timestamp("2024-01-22"), pd.Timestamp("2024-02-29")),
    ]


def test_known_soiling_rate_is_recovered() -> None:
    pred = healthy(days=360, noise=0.01)
    rain = rain_every(360, 40)
    for rate in [0.0, 0.2, 0.5]:
        soiled = inject_rain_soiling(pred, SITE, rain, rate)
        result = estimate_rate(daily_signal(soiled, SITE), rain)
        assert result["periods"] == 9  # 8 rains split the year into 9 dry periods
        assert abs(result["rate_pct_per_day"] - rate) < 0.05, rate
        assert result["ci90"][0] <= result["rate_pct_per_day"] <= result["ci90"][1]


def test_rain_recovery_shows_for_soiling_only() -> None:
    pred = healthy(days=360, noise=0.01)
    rain = rain_every(360, 40)
    clean = estimate_rate(daily_signal(pred, SITE), rain)
    soiled = estimate_rate(daily_signal(inject_rain_soiling(pred, SITE, rain, 0.5), SITE), rain)
    assert abs(clean["median_recovery_after_rain"]) < 0.02
    assert soiled["median_recovery_after_rain"] > 0.1


def test_no_dry_period_gives_no_estimate() -> None:
    pred = healthy(days=60)
    result = estimate_rate(daily_signal(pred, SITE), rain_every(60, 5))
    assert result["periods"] == 0
    assert np.isnan(result["rate_pct_per_day"])
