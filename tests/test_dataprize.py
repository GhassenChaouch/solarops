"""Tests for solarops.ingestion.dataprize (no network)."""

import pandas as pd
import pytest

from solarops.ingestion.dataprize import fahrenheit_to_celsius, to_utc_index


def test_local_times_are_localized_with_dst() -> None:
    raw = pd.DataFrame({"measured_on": ["2019-07-01 12:00", "2019-01-15 12:00"], "x": [1, 2]})
    out = to_utc_index(raw, "America/Los_Angeles")
    # Sorted by time: January (PST = UTC-8) first, then July (PDT = UTC-7).
    assert list(out.index.hour) == [20, 19]
    assert "measured_on" not in out.columns


def test_utc_column_is_used_when_present() -> None:
    raw = pd.DataFrame({"utc_measured_on": ["2025-07-01 19:00", "2025-07-01 19:00"], "x": [1, 2]})
    out = to_utc_index(raw, "America/Los_Angeles")
    assert len(out) == 1  # duplicate timestamps removed
    assert out.index[0] == pd.Timestamp("2025-07-01 19:00", tz="UTC")


def test_fahrenheit_to_celsius() -> None:
    assert fahrenheit_to_celsius(pd.Series([32.0, 212.0])).tolist() == pytest.approx([0.0, 100.0])
