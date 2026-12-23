"""Sales quote: STEG bill, net metering, and /estimate (fake archive weather, no network)."""

from copy import deepcopy
from itertools import pairwise

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api_fixtures import fake_live_weather
from solarops import quote
from solarops.quote import load_estimate_config, monthly_bill_tnd, yearly_bills

CFG = load_estimate_config()
PROGRESSIVE = deepcopy(CFG)
PROGRESSIVE["steg"]["billing"] = "progressive"


def test_whole_billing_prices_every_kwh_at_the_band_reached() -> None:
    assert monthly_bill_tnd(250, CFG) == pytest.approx(250 * 0.218)
    assert monthly_bill_tnd(350, CFG) == pytest.approx(350 * 0.341)
    assert monthly_bill_tnd(40, CFG) == pytest.approx(40 * 0.062)
    assert monthly_bill_tnd(600, CFG) == pytest.approx(600 * 0.414)
    assert monthly_bill_tnd(0, CFG) == 0


def test_progressive_billing_prices_each_band() -> None:
    # 50 x 0.062 + 50 x 0.096 + 100 x 0.176 + 50 x 0.218
    assert monthly_bill_tnd(250, PROGRESSIVE) == pytest.approx(3.1 + 4.8 + 17.6 + 10.9)


def test_net_metering_carries_the_surplus_to_the_next_month() -> None:
    bills = yearly_bills([300] * 12, [400, 200] + [0] * 10, CFG)
    # Jan: 100 kWh surplus -> Feb: 300 - 200 - 100 = 0 billed
    assert bills["billed_kwh_after"][:3] == [0, 0, 300]
    assert bills["credit_lost_kwh"] == 0
    assert bills["bill_before_tnd"] == pytest.approx(12 * 300 * 0.218, abs=0.1)
    year_end = yearly_bills([100] * 12, [0] * 11 + [150], CFG)
    assert year_end["credit_lost_kwh"] == 50  # surplus left at the end of the year


@pytest.fixture
def fake_archive(monkeypatch: pytest.MonkeyPatch) -> None:
    fetch, _ = fake_live_weather()

    def archive(site, start, end):
        days = (pd.Timestamp(end) - pd.Timestamp(start)).days + 2
        weather = fetch(site, past_days=0, forecast_days=days)
        offset = pd.Timestamp(start, tz="UTC") - weather.index[0].normalize()
        weather.index = weather.index + offset
        return weather

    monkeypatch.setattr(quote.openmeteo, "fetch_archive", archive)


def test_estimate_endpoint(client: TestClient, fake_archive) -> None:
    body = client.post(
        "/estimate",
        json={"site_id": "tunis", "capacity_kwp": 3, "monthly_consumption_kwh": [350]},
    ).json()
    assert len(body["weather_years"]) == CFG["yield"]["years"]
    assert len(body["monthly_kwh"]) == 12
    assert body["yearly_kwh"] == pytest.approx(sum(body["monthly_kwh"]), rel=0.01)
    assert body["capacity_kwp"] == 3
    assert body["price_tnd"] == 3 * CFG["system"]["price_tnd_per_kwp"]
    assert body["subsidy_tnd"] == min(0.3 * body["price_tnd"], 3000)
    assert body["bill_after_tnd"] < body["bill_before_tnd"]
    assert body["payback_years"] == pytest.approx(
        body["net_price_tnd"] / body["saving_tnd_per_year"], abs=0.1
    )
    # one saving per year of life, never growing as the panels age, adding up to the total
    yearly = body["yearly_saving_tnd"]
    assert len(yearly) == body["lifetime_years"]
    assert all(a >= b for a, b in pairwise(yearly))
    assert sum(yearly) == pytest.approx(body["lifetime_saving_tnd"], abs=body["lifetime_years"])
    # the same sunny day every day: every year alike, so the bad year equals the mean
    assert body["yearly_kwh_p90"] == pytest.approx(body["yearly_kwh"], rel=0.01)


def test_estimate_input_errors(client: TestClient, fake_archive) -> None:
    ok = {"latitude": 36.8, "longitude": 10.2, "monthly_consumption_kwh": [300]}
    assert client.post("/estimate", json=ok).status_code == 200
    five_months = {**ok, "monthly_consumption_kwh": [1] * 5}
    assert client.post("/estimate", json=five_months).status_code == 422
    assert client.post("/estimate", json={**ok, "monthly_consumption_kwh": [-5]}).status_code == 422
    assert client.post("/estimate", json={**ok, "capacity_kwp": 0}).status_code == 422
    no_place = {"monthly_consumption_kwh": [300]}
    assert client.post("/estimate", json=no_place).status_code == 422
