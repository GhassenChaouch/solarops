"""Tests for solarops.validation.schemas: good frames pass, broken ones fail."""

import pandas as pd
import pandera.errors
import pytest

from solarops.validation import schemas


def weather_frame(**overrides) -> pd.DataFrame:
    index = pd.date_range("2024-07-01 10:00", periods=3, freq="h", tz="UTC", name="time")
    data = {"ghi_wm2": [500.0, 700.0, 800.0], "temp_air_c": [25.0, 27.0, 28.0]}
    data.update(overrides)
    return pd.DataFrame(data, index=index)


def test_valid_weather_passes() -> None:
    schemas.weather.validate(weather_frame())


def test_naive_timestamps_fail() -> None:
    df = weather_frame()
    df.index = df.index.tz_localize(None)
    with pytest.raises(pandera.errors.SchemaError):
        schemas.weather.validate(df)


def test_unsorted_index_fails() -> None:
    df = weather_frame().iloc[::-1]
    with pytest.raises(pandera.errors.SchemaError):
        schemas.weather.validate(df)


def test_impossible_irradiance_fails() -> None:
    with pytest.raises(pandera.errors.SchemaError):
        schemas.weather.validate(weather_frame(ghi_wm2=[500.0, 2500.0, 800.0]))


def test_forecast_columns_are_checked_by_pattern() -> None:
    with pytest.raises(pandera.errors.SchemaError):
        schemas.weather.validate(weather_frame(ghi_wm2_d1=[-5.0, 0.0, 0.0]))


def test_processed_needs_whole_hours() -> None:
    df = weather_frame().assign(ac_power_w=[1.0, 2.0, 3.0], poa_wm2=[1.0, 2.0, 3.0], is_valid=True)
    schemas.processed.validate(df)
    df.index = df.index + pd.Timedelta("15min")
    with pytest.raises(pandera.errors.SchemaError):
        schemas.processed.validate(df)
