"""Tests for solarops.features.build (no network)."""

import numpy as np
import pandas as pd
import pytest

from solarops.config import get_site
from solarops.features.build import (
    FEATURE_COLUMNS,
    add_power_lags,
    build_features,
    weather_from,
)

SITE = get_site("tunis")


def hourly_weather(days: int = 3, prefix: str = "", suffix: str = "") -> pd.DataFrame:
    """Fake clear-ish weather: irradiance follows a bell curve around local noon."""
    index = pd.date_range("2024-06-01 01:00", periods=24 * days, freq="h", tz="UTC", name="time")
    hour = (index - pd.Timedelta(minutes=30)).hour + 0.5
    bell = np.clip(np.cos((hour - 11.5) / 12 * np.pi), 0, None)  # Tunis noon ~ 11:30 UTC
    base = {
        "ghi_wm2": 900 * bell,
        "dni_wm2": 800 * bell,
        "dhi_wm2": 100 * bell,
        "gti_wm2": 950 * bell,
        "temp_air_c": 20 + 10 * bell,
        "cloud_cover_pct": 5.0,
        "wind_speed_ms": 3.0,
    }
    return pd.DataFrame({f"{prefix}{k}{suffix}": v for k, v in base.items()}, index=index)


def test_features_have_fixed_columns_and_no_power_input() -> None:
    weather = hourly_weather().assign(ac_power_w=1e9)  # a crazy target must not matter
    features = build_features(weather, SITE, "observed")
    assert list(features.columns) == FEATURE_COLUMNS
    same = build_features(weather.drop(columns="ac_power_w"), SITE, "observed")
    pd.testing.assert_frame_equal(features, same)


def test_all_sources_give_the_same_features_for_the_same_weather() -> None:
    observed = build_features(hourly_weather(), SITE, "observed")
    hfc = build_features(hourly_weather(prefix="hfc_"), SITE, "hfc")
    d1 = build_features(hourly_weather(suffix="_d1"), SITE, "d1")
    pd.testing.assert_frame_equal(observed, hfc)
    pd.testing.assert_frame_equal(observed, d1)


def test_missing_source_columns_raise() -> None:
    with pytest.raises(KeyError):
        weather_from(hourly_weather(), "d2")


def test_physics_and_sun_features_are_sensible() -> None:
    f = build_features(hourly_weather(), SITE, "observed")
    night = f["sun_elevation_deg"] < 0
    assert (f.loc[night, "physics_kw_per_kwp"] == 0).all()
    assert f["physics_kw_per_kwp"].max() < 1.0  # the inverter is smaller than the array
    assert f.loc[~night, "physics_kw_per_kwp"].max() > 0.5
    assert f["clearsky_index"].between(0, 1.5).all()
    assert np.allclose(f["hour_sin"] ** 2 + f["hour_cos"] ** 2, 1)


def test_power_lags_never_use_data_newer_than_the_issue_time() -> None:
    index = pd.date_range("2024-06-01 01:00", periods=24 * 4, freq="h", tz="UTC", name="time")
    power = pd.Series(np.arange(len(index), dtype=float), index=index)  # value = hour number
    features = pd.DataFrame(index=index)
    for horizon in [1, 6, 24, 25, 48]:
        lagged = add_power_lags(features, power, horizon)
        issue_position = np.arange(len(index)) - horizon  # last hour known at issue time
        used = lagged["power_same_hour_lag"].to_numpy()
        ok = ~np.isnan(used)
        assert ok.any()
        assert (used[ok] <= issue_position[ok]).all(), horizon
        # the 24h mean ends exactly at the issue time
        mean = lagged["power_mean_24h_lag"].to_numpy()
        ok = ~np.isnan(mean) & (issue_position >= 23)  # full 24 h windows only
        assert np.allclose(mean[ok], issue_position[ok] - 11.5)


def test_same_hour_lag_picks_yesterday_or_two_days_ago() -> None:
    index = pd.date_range("2024-06-01 01:00", periods=24 * 4, freq="h", tz="UTC", name="time")
    power = pd.Series(np.arange(len(index), dtype=float), index=index)
    features = pd.DataFrame(index=index)
    t = index[-1]
    assert add_power_lags(features, power, 24).loc[t, "power_same_hour_lag"] == power[t] - 24
    assert add_power_lags(features, power, 30).loc[t, "power_same_hour_lag"] == power[t] - 48


def test_horizon_must_be_positive() -> None:
    with pytest.raises(ValueError):
        add_power_lags(pd.DataFrame(), pd.Series(dtype=float), 0)
