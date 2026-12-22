"""Tests for solarops.ingestion.build (no network)."""

import numpy as np
import pandas as pd

from solarops.ingestion.build import to_hourly
from solarops.validation.schemas import FLAG_COLUMNS


def quarter_hours(n: int = 8) -> pd.DataFrame:
    index = pd.date_range("2024-07-01 12:15", periods=n, freq="15min", tz="UTC", name="time")
    df = pd.DataFrame(
        {
            "ac_power_w": 1000.0,
            "poa_wm2": 800.0,
            "module_temp_c": 50.0,
            "ambient_temp_c": 30.0,
            **dict.fromkeys(FLAG_COLUMNS, False),
            "is_valid": True,
        },
        index=index,
    )
    return df


def test_hour_label_is_bin_end_and_values_are_means() -> None:
    df = quarter_hours()
    df.iloc[:4, df.columns.get_loc("ac_power_w")] = [1000.0, 2000.0, 3000.0, 4000.0]
    hourly = to_hourly(df, min_coverage=0.5)
    # 12:15, 12:30, 12:45, 13:00 -> hour (12:00, 13:00], labelled 13:00
    assert hourly.index[0] == pd.Timestamp("2024-07-01 13:00", tz="UTC")
    assert hourly.loc[hourly.index[0], "ac_power_w"] == 2500.0


def test_one_flagged_quarter_invalidates_the_hour() -> None:
    df = quarter_hours()
    df.iloc[1, df.columns.get_loc("is_valid")] = False
    df.iloc[1, df.columns.get_loc("flag_ratio")] = True
    hourly = to_hourly(df, min_coverage=0.5)
    assert not hourly["is_valid"].iloc[0]
    assert hourly["flag_ratio"].iloc[0]
    assert hourly["is_valid"].iloc[1]


def test_low_coverage_hour_is_missing() -> None:
    df = quarter_hours()
    df.iloc[:3, df.columns.get_loc("ac_power_w")] = np.nan  # 1 of 4 quarters left
    hourly = to_hourly(df, min_coverage=0.5)
    assert np.isnan(hourly["ac_power_w"].iloc[0])
