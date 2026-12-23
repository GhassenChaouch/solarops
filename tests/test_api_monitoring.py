"""API: /expected and /alerts. TestClient on the small synthetic store, no network."""

import numpy as np
from fastapi.testclient import TestClient

from api_fixtures import MEASURED, measured_frame
from solarops.api.service import zero_at_night
from solarops.api.store import Store
from solarops.models import lgbm
from solarops.models.baseline import physics_baseline
from solarops.models.performance import performance_features

RANGE = {"site_id": "pvdaq_1423", "start": "2022-06-01", "end": "2022-06-07"}


def test_expected_returns_hours_and_days(client: TestClient) -> None:
    body = client.get("/expected", params=RANGE).json()
    assert body["feature_set"] == "weather_sensors"
    assert len(body["hourly"]) == 7 * 24
    assert len(body["daily"]) == 7
    assert body["in_sample"] is True  # the test model was trained on this year
    day = body["daily"][0]
    # synthetic power is a clean function of irradiance: the model should be close
    assert 0.8 < day["ratio"] < 1.2
    assert day["actual_kwh"] > 0


def test_expected_uses_the_training_feature_pipeline(client: TestClient, api_store: Store) -> None:
    """Serving = training: same features, same model, same numbers."""
    body = client.get("/expected", params={**RANGE, "feature_set": "weather"}).json()
    df = measured_frame().loc["2022-06-01 01:00":"2022-06-08 00:00"]
    booster, info = api_store.model("pvdaq_1423_performance_weather")
    features = performance_features(df, MEASURED, "weather")
    direct = lgbm.predict(booster, features, physics_baseline(features, info["physics_scale"]))
    direct = zero_at_night(direct.fillna(0), features)  # the only step added at serving
    served = np.array([h["expected_kw"] for h in body["hourly"]])
    assert np.allclose(served, (direct.fillna(0) * MEASURED.capacity_kwp).round(3))


def test_expected_errors(client: TestClient) -> None:
    assert client.get("/expected", params={**RANGE, "site_id": "nowhere"}).status_code == 404
    assert client.get("/expected", params={**RANGE, "site_id": "tunis"}).status_code == 404
    assert client.get("/expected", params={**RANGE, "end": "2022-08-01"}).status_code == 422
    assert client.get("/expected", params={**RANGE, "end": "2022-05-01"}).status_code == 422
    assert client.get("/expected", params={**RANGE, "start": "bad"}).status_code == 422
    out_of_data = {**RANGE, "start": "2030-01-01", "end": "2030-01-02"}
    assert client.get("/expected", params=out_of_data).status_code == 404
    no_model = {**RANGE, "site_id": "pvdaq_4"}
    assert client.get("/expected", params=no_model).status_code == 404


def test_alerts_filters(client: TestClient) -> None:
    every = client.get("/alerts").json()
    assert [a["detected"] for a in every] == ["2022-06-12", "2022-03-02", "2021-01-06"]
    assert every[0]["open"] is True and every[0]["end"] is None
    assert len(client.get("/alerts", params={"site_id": "pvdaq_1423"}).json()) == 2
    assert len(client.get("/alerts", params={"kind": "snow"}).json()) == 1
    assert len(client.get("/alerts", params={"since": "2022-03-03"}).json()) == 1
    assert client.get("/alerts", params={"kind": "aliens"}).status_code == 422
    assert client.get("/alerts", params={"site_id": "nowhere"}).status_code == 404


def test_alerts_carry_lost_energy_in_kwh_and_tnd(client: TestClient) -> None:
    """Whole-system loss = loss per kWp x capacity; money = kWh x STEG tariff."""
    from solarops.config import load_sites
    from solarops.monitoring.signals import load_monitoring_config

    tariff = load_monitoring_config()["cleaning"]["tariff_tnd_per_kwh"]
    for alert in client.get("/alerts").json():
        kwp = load_sites()[alert["site_id"]].capacity_kwp
        assert alert["lost_kwh"] == round(alert["lost_kwh_per_kwp"] * kwp, 1)
        assert abs(alert["lost_tnd"] - alert["lost_kwh"] * tariff) < 0.1
