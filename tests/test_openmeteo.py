"""Tests for solarops.ingestion.openmeteo (no network: a saved-style sample response)."""

import itertools
from datetime import date

import pandas as pd
import pytest

from solarops.config import get_site
from solarops.ingestion import openmeteo
from solarops.ingestion.openmeteo import (
    WEATHER_VARIABLES,
    date_chunks,
    openmeteo_azimuth,
    parse_hourly,
)

SAMPLE = {
    "latitude": 36.8,
    "longitude": 10.2,
    "hourly_units": {"time": "iso8601", "shortwave_radiation": "W/m²"},
    "hourly": {
        "time": ["2024-07-01T11:00", "2024-07-01T12:00"],
        "shortwave_radiation": [850.0, None],
        "temperature_2m": [31.5, 32.0],
    },
}


def test_parse_hourly_gives_utc_index_and_our_names() -> None:
    df = parse_hourly(SAMPLE, WEATHER_VARIABLES)
    assert list(df.columns) == ["ghi_wm2", "temp_air_c"]
    assert df.index[0] == pd.Timestamp("2024-07-01 11:00", tz="UTC")
    assert df["ghi_wm2"].isna().iloc[1]  # null -> NaN


def test_date_chunks_cover_the_range_without_overlap() -> None:
    chunks = date_chunks(date(2020, 1, 1), date(2021, 12, 31), 366)
    assert chunks[0] == (date(2020, 1, 1), date(2020, 12, 31))  # 2020 is a leap year
    assert chunks[-1][1] == date(2021, 12, 31)
    assert all(b[0] > a[1] for a, b in itertools.pairwise(chunks))


def test_azimuth_convention() -> None:
    assert openmeteo_azimuth(180) == 0  # south
    assert openmeteo_azimuth(90) == -90  # east
    assert openmeteo_azimuth(270) == 90  # west


def test_air_quality_before_cams_start_needs_no_api_call(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_network(*_args, **_kwargs):
        raise AssertionError("API must not be called")

    monkeypatch.setattr(openmeteo, "_get_json", no_network)
    df = openmeteo.fetch_air_quality(get_site("pvdaq_1418"), date(2019, 1, 1), date(2019, 1, 2))
    assert len(df) == 48
    assert df.isna().all().all()


def test_previous_runs_column_names(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake(_url, params):
        names = params["hourly"].split(",")
        return {"hourly": {"time": ["2024-07-01T12:00"], **{n: [1.0] for n in names}}}

    monkeypatch.setattr(openmeteo, "_get_json", fake)
    df = openmeteo.fetch_previous_runs(get_site("tunis"), date(2024, 7, 1), date(2024, 7, 1))
    assert {"ghi_wm2_d1", "ghi_wm2_d2", "temp_air_c_d1"} <= set(df.columns)
