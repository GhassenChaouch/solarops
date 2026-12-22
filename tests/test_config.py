"""Tests for solarops.config: site registry and settings."""

import pytest

from solarops.config import data_path, get_site, load_settings, load_sites


def test_all_site_kinds_are_loaded() -> None:
    sites = load_sites()
    kinds = {site.kind for site in sites.values()}
    assert kinds == {"pvdaq", "dataprize", "simulated"}
    assert {"pvdaq_1423", "dataprize_2107", "tunis"} <= set(sites)


def test_pvdaq_site_fields() -> None:
    site = get_site("pvdaq_1423")
    assert site.system_id == 1423
    assert site.capacity_kwp == 6.0
    assert site.data_start == "2015-11"
    assert site.metrics["ac_power"] == [4854, 4860]


def test_local_clock_follows_dst_flag() -> None:
    assert get_site("pvdaq_1418").local_clock == "America/Los_Angeles"
    # Golden, CO logs in MST all year: UTC-7 is 'Etc/GMT+7'.
    assert get_site("pvdaq_4").local_clock == "Etc/GMT+7"


def test_unknown_site_raises() -> None:
    with pytest.raises(KeyError):
        get_site("nowhere")


def test_settings_and_data_paths(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    assert load_settings()["resample"]["processed_freq"] == "1h"
    assert data_path("processed").parts[-2:] == ("data", "processed")
    monkeypatch.setenv("SOLAROPS_DATA_DIR", str(tmp_path))
    assert data_path("processed") == tmp_path / "processed"


def test_utc_from_local_flag() -> None:
    assert get_site("pvdaq_1423").utc_from_local
    assert get_site("pvdaq_1423").local_clock == "Etc/GMT+8"
    assert not get_site("pvdaq_1418").utc_from_local
