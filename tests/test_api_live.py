"""API: /forecast and /cleaning, with Open-Meteo replaced by synthetic weather."""

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api_fixtures import fake_live_weather
from solarops.api import service
from solarops.api.main import app, get_store
from solarops.api.store import Store
from solarops.ingestion import openmeteo


@pytest.fixture
def live(monkeypatch: pytest.MonkeyPatch):
    """Patch the live fetch and the clock; returns a function to set the rain."""

    def use(rain_on: dict[int, float] | None = None) -> None:
        fetch, now = fake_live_weather(rain_on)
        monkeypatch.setattr(service.openmeteo, "fetch_live", fetch)
        monkeypatch.setattr(service, "now_hour", lambda: now.floor("h"))
        monkeypatch.setattr(service, "site_today", lambda site: now.date())

    use()
    return use


def test_forecast_for_a_registered_site(client: TestClient, live) -> None:
    body = client.get("/forecast", params={"site_id": "tunis"}).json()
    assert body["method"] == "model"
    assert body["issued_at"].startswith("2024-06-15T12:00")
    hours = body["hourly"]
    assert len(hours) == 48
    assert [h["horizon_h"] for h in hours[:3]] == [1, 2, 3]
    assert all(h["kw"] >= 0 for h in hours)
    night = [h for h in hours if pd.Timestamp(h["time"]).hour in (22, 23, 0, 1, 2)]  # Tunis
    assert night and all(h["kw"] == 0 for h in night)
    assert max(h["kw"] for h in hours) > 3  # a sunny June day on 10 kWp
    assert sum(d["kwh"] for d in body["daily"]) == pytest.approx(
        sum(h["kw"] for h in hours), abs=0.1
    )


def test_forecast_anywhere_and_physics_fallback(client: TestClient, live, tmp_path) -> None:
    body = client.get("/forecast", params={"lat": 36.8, "lon": 10.2, "kwp": 5}).json()
    assert body["site_id"] == "custom" and body["capacity_kwp"] == 5
    assert body["timezone"] == "Etc/GMT-1"  # UTC+1 from the longitude
    empty = Store(models=tmp_path, processed=tmp_path, monitoring=tmp_path)
    app.dependency_overrides[get_store] = lambda: empty
    fallback = client.get("/forecast", params={"site_id": "tunis"}).json()
    assert fallback["method"] == "physics" and fallback["model"] is None


def test_forecast_input_errors(client: TestClient, live) -> None:
    assert client.get("/forecast").status_code == 422
    assert client.get("/forecast", params={"lat": 95, "lon": 0}).status_code == 422
    assert client.get("/forecast", params={"lat": 30, "lon": 0, "kwp": -1}).status_code == 422
    assert client.get("/forecast", params={"site_id": "nowhere"}).status_code == 404


def test_weather_outage_is_a_503(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def down(*args, **kwargs):
        raise openmeteo.WeatherUnavailable("no network")

    monkeypatch.setattr(service.openmeteo, "fetch_live", down)
    assert client.get("/forecast", params={"site_id": "tunis"}).status_code == 503
    assert client.get("/cleaning", params={"site_id": "tunis"}).status_code == 503


def test_cleaning_counts_dry_days_and_waits_for_rain(client: TestClient, live) -> None:
    live({-40: 12.0})  # washing rain 40 days ago, then dry
    body = client.get("/cleaning", params={"site_id": "tozeur"}).json()
    # Tozeur's assumed rate is 0.45 %/day: 40 dry days -> 18 %
    assert body["soiling_loss_pct"] == pytest.approx(18.0)
    assert body["last_washing_rain"] == "2024-05-06"
    assert len(body["rain_next_days"]) == 7

    live({-40: 12.0, 3: 15.0})  # and rain coming in 3 days
    waiting = client.get("/cleaning", params={"site_id": "tozeur"}).json()
    assert waiting["action"] == "wait_for_rain"
    assert "2024-06-18" in waiting["reason"]


def test_cleaning_after_a_recent_cleaning(client: TestClient, live) -> None:
    live({-40: 12.0})
    body = client.get("/cleaning", params={"site_id": "gabes", "last_cleaned": "2024-06-10"}).json()
    assert body["soiling_loss_pct"] == pytest.approx(5 * 0.3)  # 5 dry days at 0.3 %/day
    assert body["action"] == "not_yet"
    # L* exists in a sunny June at Gabes: the advice says from when a visit pays
    days_left = (body["clean_at_loss_pct"] - body["soiling_loss_pct"]) / 0.3
    expected = pd.Timestamp("2024-06-15") + pd.Timedelta(days=int(-(-days_left // 1)))
    assert pd.Timestamp(body["worth_it_from"]) == expected


def test_cleaning_never_pays_when_the_threshold_is_above_the_cap(client: TestClient, live) -> None:
    live({-40: 12.0})
    body = client.get("/cleaning", params={"site_id": "tozeur"}).json()
    # 150 TND a visit, 0.45 %/day: L* > 25 % -> cheaper to wait for rain (as in the backtest)
    assert body["clean_at_loss_pct"] is None
    assert body["action"] == "not_yet" and body["worth_it_from"] is None
