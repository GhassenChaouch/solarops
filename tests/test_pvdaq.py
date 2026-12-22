"""Tests for solarops.ingestion.pvdaq (no network: small hand-made frames)."""

from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd

from solarops.config import get_site
from solarops.ingestion.pvdaq import (
    month_days,
    pivot_wide,
    resample_mean,
    standardize,
    to_utc,
)


def long_frame(
    local: list[str], utc: list[str | None], metric_ids: list[int], values
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "measured_on": pd.to_datetime(local),
            "utc_measured_on": pd.to_datetime(utc),
            "metric_id": metric_ids,
            "value": values,
        }
    )


def test_to_utc_keeps_existing_utc() -> None:
    df = long_frame(["2019-07-01 00:00"], ["2019-07-01 07:00"], [1], [1.0])
    assert to_utc(df, "America/Los_Angeles").iloc[0] == pd.Timestamp("2019-07-01 07:00", tz="UTC")


def test_to_utc_rebuilds_missing_with_dst_and_fixed_offset() -> None:
    df = long_frame(["2019-07-01 12:00", "2019-01-15 12:00"], [None, None], [1, 1], [1.0, 2.0])
    dst = to_utc(df, "America/Denver")  # follows DST: UTC-6 in July, UTC-7 in January
    assert list(dst.dt.hour) == [18, 19]
    fixed = to_utc(df, "Etc/GMT+7")  # MST all year: UTC-7 in both seasons
    assert list(fixed.dt.hour) == [19, 19]


def test_to_utc_drops_nonexistent_dst_hour() -> None:
    # 02:30 local does not exist on 2019-03-10 in the US (clocks jump 02:00 -> 03:00).
    df = long_frame(["2019-03-10 02:30"], [None], [1], [1.0])
    assert to_utc(df, "America/Los_Angeles").isna().all()


def test_pivot_wide_averages_duplicates() -> None:
    df = long_frame(
        ["2019-07-01 00:00"] * 3,
        ["2019-07-01 07:00"] * 3,
        [10, 10, 20],
        [1.0, 3.0, 5.0],
    )
    wide = pivot_wide(df, "America/Los_Angeles")
    assert list(wide.columns) == [10, 20]
    assert wide.loc[wide.index[0], 10] == 2.0
    assert str(wide.index.tz) == "UTC"


def test_standardize_sums_inverters_and_skips_broken_temps() -> None:
    site = replace(
        get_site("pvdaq_1423"),
        metrics={"ac_power": [1, 2], "poa_irradiance": 3, "module_temp": [4, 5], "ambient_temp": 6},
    )
    idx = pd.date_range("2019-07-01", periods=2, freq="1min", tz="UTC")
    wide = pd.DataFrame(
        {
            1: [100.0, 100.0],
            2: [50.0, np.nan],
            3: [800.0, 810.0],
            4: [40.0, 41.0],
            5: [700.0, 43.0],
            6: [30.0, 30.0],
        },
        index=idx,
    )
    out = standardize(wide, site)
    assert out["ac_power_w"].iloc[0] == 150.0
    assert np.isnan(out["ac_power_w"].iloc[1])  # one inverter missing -> total unknown
    assert out["module_temp_c"].iloc[0] == 40.0  # 700 degC reading ignored
    assert out["module_temp_c"].iloc[1] == 42.0


def test_resample_labels_bin_end_and_checks_coverage() -> None:
    idx = pd.date_range("2019-07-01 00:01", periods=30, freq="1min", tz="UTC")  # 00:01..00:30
    df = pd.DataFrame({"x": np.arange(30, dtype=float)}, index=idx)
    df = df.drop(df.index[20:28])  # 8 missing minutes in the second bin
    out = resample_mean(df, "15min", min_coverage=0.5)
    # Bin (00:00, 00:15] is labelled 00:15 and holds minutes 1..15 -> mean of 0..14.
    assert out.loc[pd.Timestamp("2019-07-01 00:15", tz="UTC"), "x"] == 7.0
    # Bin (00:15, 00:30] has 7 of 15 samples (< 50%) -> dropped.
    assert np.isnan(out.loc[pd.Timestamp("2019-07-01 00:30", tz="UTC"), "x"])


def test_month_days() -> None:
    days = month_days("2020-02")
    assert days[0] == date(2020, 2, 1)
    assert len(days) == 29


def test_to_utc_can_ignore_a_wrong_source_utc() -> None:
    # Logger on PST all year, but the source UTC column applied DST (1 h early in July).
    df = long_frame(["2019-07-01 12:00"], ["2019-07-01 19:00"], [1], [1.0])
    assert to_utc(df, "Etc/GMT+8").iloc[0].hour == 19  # source UTC kept by default
    assert to_utc(df, "Etc/GMT+8", from_local=True).iloc[0].hour == 20
