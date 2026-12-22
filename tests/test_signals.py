"""Tests for solarops.monitoring.signals (no network)."""

import numpy as np

from monitoring_data import SITE, healthy
from solarops.monitoring.signals import daily_signal, hourly_ratio_table, usable_hours


def test_daily_ratio_is_one_for_a_healthy_system() -> None:
    daily = daily_signal(healthy(days=30, noise=0.0), SITE)
    assert len(daily) == 30
    assert np.allclose(daily["ratio"], 1.0)
    assert daily["clear"].all()


def test_low_expected_hours_are_not_used() -> None:
    pred = healthy(days=2)
    pred.iloc[5, pred.columns.get_loc("expected")] = 0.01
    used = usable_hours(pred)
    assert pred.index[5] not in used.index
    assert (used["expected"] >= 0.15).all()


def test_days_without_data_are_gaps_not_zeros() -> None:
    pred = healthy(days=10)
    pred.loc["2024-01-05", "actual"] = np.nan
    daily = daily_signal(pred, SITE)
    assert len(daily) == 10
    assert np.isnan(daily.loc["2024-01-05", "ratio"])


def test_hourly_table_shows_a_shaded_hour() -> None:
    pred = healthy(days=10, noise=0.0)
    local = (pred.index - np.timedelta64(30, "m")).tz_convert(SITE.timezone).hour
    pred.loc[local == 9, "actual"] *= 0.5
    table = hourly_ratio_table(pred, SITE)
    assert np.allclose(table[9], 0.5)
    assert np.allclose(table[12], 1.0)
