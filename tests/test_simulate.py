"""Tests for solarops.ingestion.simulate (no network: clear-sky weather made with pvlib)."""

import pandas as pd
import pvlib
import pytest

from solarops.config import get_site, load_settings
from solarops.ingestion.simulate import simulate_power


@pytest.fixture
def clear_day_weather() -> pd.DataFrame:
    """One clear summer day in Tunis, hourly, labelled by hour end like Open-Meteo."""
    site = get_site("tunis")
    index = pd.date_range("2024-06-21 01:00", periods=24, freq="h", tz="UTC")
    location = pvlib.location.Location(site.latitude, site.longitude)
    clear = location.get_clearsky(index - pd.Timedelta(minutes=30))
    clear.index = index
    return pd.DataFrame(
        {
            "ghi_wm2": clear["ghi"],
            "dni_wm2": clear["dni"],
            "dhi_wm2": clear["dhi"],
            "temp_air_c": 30.0,
            "wind_speed_ms": 2.0,
        },
        index=index,
    )


def test_no_power_at_night(clear_day_weather: pd.DataFrame) -> None:
    out = simulate_power(clear_day_weather, get_site("tunis"))
    night = out["solar_elevation_deg"] < -1
    assert night.any()
    assert (out.loc[night, "ac_power_w"] == 0).all()


def test_peak_below_inverter_rating(clear_day_weather: pd.DataFrame) -> None:
    site = get_site("tunis")
    out = simulate_power(clear_day_weather, site)
    ac_rating_w = site.capacity_kwp * 1000 / load_settings()["simulation"]["dc_ac_ratio"]
    assert 0 < out["ac_power_w"].max() <= ac_rating_w + 1e-6


def test_clear_summer_day_energy_is_plausible(clear_day_weather: pd.DataFrame) -> None:
    site = get_site("tunis")
    out = simulate_power(clear_day_weather, site)
    kwh_per_kwp = out["ac_power_w"].sum() / 1000 / site.capacity_kwp  # hourly values
    # A clear June day in Tunis on a 30 degree south-facing array: roughly 5-8 kWh/kWp.
    assert 5 < kwh_per_kwp < 8


def test_hot_cells_produce_less(clear_day_weather: pd.DataFrame) -> None:
    site = get_site("tunis")
    cool = simulate_power(clear_day_weather.assign(temp_air_c=10.0), site)
    hot = simulate_power(clear_day_weather.assign(temp_air_c=40.0), site)
    assert hot["ac_power_w"].sum() < cool["ac_power_w"].sum()
