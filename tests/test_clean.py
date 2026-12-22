"""Tests for solarops.ingestion.clean: synthetic clear days with injected defects."""

import numpy as np
import pandas as pd
import pvlib
import pytest

from solarops.config import get_site
from solarops.ingestion.clean import clean, run_lengths
from solarops.validation import schemas

SITE = get_site("pvdaq_1423")  # 6 kWp, Las Vegas


@pytest.fixture
def two_clear_days() -> pd.DataFrame:
    """15-min data for two clear days: POA from pvlib clear-sky, AC = 0.85 x kWp x POA/1000."""
    index = pd.date_range("2019-06-01 07:15", periods=2 * 96, freq="15min", tz="UTC", name="time")
    location = pvlib.location.Location(SITE.latitude, SITE.longitude)
    ghi = location.get_clearsky(index - pd.Timedelta("7.5min"))["ghi"]
    poa = ghi.to_numpy() * 1.05
    return pd.DataFrame(
        {
            "ac_power_w": 0.85 * SITE.capacity_kwp * poa,
            "poa_wm2": poa,
            "module_temp_c": 45.0,
            "ambient_temp_c": 30.0,
        },
        index=index,
    )


def noon(df: pd.DataFrame, day: int = 0) -> pd.Timestamp:
    """Index label nearest local solar noon (about 19:00 UTC in Las Vegas)."""
    return df.index[
        df.index.get_indexer([pd.Timestamp("2019-06-01 19:00", tz="UTC")])[0] + 96 * day
    ]


def test_clean_data_stays_valid_and_matches_schema(two_clear_days: pd.DataFrame) -> None:
    out, report = clean(two_clear_days, SITE)
    schemas.cleaned.validate(out)
    assert report["valid_share_of_daytime"] > 0.9


def test_night_values_are_zeroed(two_clear_days: pd.DataFrame) -> None:
    df = two_clear_days.copy()
    night_label = df.index[0]  # 00:15 local: night
    df.loc[night_label, "ac_power_w"] = -80.0
    out, _ = clean(df, SITE)
    assert out.loc[night_label, "flag_night"]
    assert out.loc[night_label, "ac_power_w"] == 0.0
    assert not out.loc[night_label, "is_valid"]


def test_impossible_ac_becomes_nan_and_flagged(two_clear_days: pd.DataFrame) -> None:
    df = two_clear_days.copy()
    t = noon(df)
    df.loc[t, "ac_power_w"] = 5 * SITE.capacity_kwp * 1000
    out, _ = clean(df, SITE)
    assert out.loc[t, "flag_outlier"]
    assert not out.loc[t, "is_valid"]


def test_stuck_values_are_removed(two_clear_days: pd.DataFrame) -> None:
    df = two_clear_days.copy()
    t = noon(df)
    stuck = df.index[(df.index >= t) & (df.index < t + pd.Timedelta("3h"))]
    df.loc[stuck, "ac_power_w"] = 2500.0
    out, _ = clean(df, SITE)
    assert out.loc[stuck, "flag_stuck"].all()


def test_short_gap_is_filled_long_gap_is_not(two_clear_days: pd.DataFrame) -> None:
    df = two_clear_days.copy()
    t = noon(df)
    short = df.index[(df.index > t) & (df.index <= t + pd.Timedelta("30min"))]
    long = df.index[(df.index > t + pd.Timedelta("2h")) & (df.index <= t + pd.Timedelta("4h"))]
    df.loc[short.union(long), "ac_power_w"] = np.nan
    out, _ = clean(df, SITE)
    assert out.loc[short, "ac_power_w"].notna().all()
    assert out.loc[short, "flag_filled"].all()
    assert out.loc[long, "ac_power_w"].isna().all()


def test_outage_day_is_flagged_but_kept(two_clear_days: pd.DataFrame) -> None:
    df = two_clear_days.copy()
    second_day = df.index >= df.index[0] + pd.Timedelta("1D")
    df.loc[second_day, "ac_power_w"] = 0.0
    out, report = clean(df, SITE)
    daytime_second = second_day & ~out["flag_night"]
    assert out.loc[daytime_second, "flag_outage"].all()
    assert (out.loc[daytime_second, "ac_power_w"] == 0).all()  # values kept for Phase 4
    assert report["outage_days"] == 1


def test_low_ratio_is_flagged(two_clear_days: pd.DataFrame) -> None:
    df = two_clear_days.copy()
    t = noon(df)
    df.loc[t, "ac_power_w"] *= 0.2  # e.g. one string down
    out, _ = clean(df, SITE)
    assert out.loc[t, "flag_ratio"]


def test_run_lengths() -> None:
    assert run_lengths(pd.Series([1, 1, 2, 2, 2, 1])).tolist() == [2, 2, 3, 3, 3, 1]
