"""Dashboard wording rules (pure functions, no Streamlit, no network)."""

import pytest

from solarops.api.schemas import AlertKind
from solarops.dashboard.labels import (
    PROBLEMS,
    cumulative_savings,
    energy,
    health_band,
    problem,
    site_label,
    weather_word,
)


def test_every_alert_kind_has_client_wording() -> None:
    assert set(PROBLEMS) == set(AlertKind.__args__)
    for info in PROBLEMS.values():
        assert info.label and info.meaning and info.action
    assert problem("aliens").label == "aliens"  # unknown kinds are shown as they are


@pytest.mark.parametrize(
    ("score", "band"), [(100, "Healthy"), (90, "Watch"), (60, "Needs attention")]
)
def test_health_band(score: float, band: str) -> None:
    assert health_band(score) == band


def test_demo_sites_are_labelled() -> None:
    assert site_label("RTC NV", measured=True) == "Demo · RTC NV"
    assert site_label("Tunis", measured=False) == "Tunis"


def test_weather_word() -> None:
    assert weather_word(10, 0)[0] == "Sunny"
    assert weather_word(50, 0)[0] == "Partly cloudy"
    assert weather_word(90, 0)[0] == "Cloudy"
    assert weather_word(10, 5)[0] == "Rain"


def test_cumulative_savings_crosses_zero_near_payback() -> None:
    balance = cumulative_savings(net_price=6000, yearly_saving=[1000] * 25)
    assert len(balance) == 26
    assert balance[0] == -6000 and balance[6] == 0 and balance[-1] == 19000


def test_energy_units() -> None:
    assert energy(850) == "850 kWh"
    assert energy(25_000) == "25.0 MWh"
