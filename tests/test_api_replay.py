"""/live and /live/daily: the replay simulator seen through the API (Phase 8)."""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from solarops.api.main import app, get_store
from solarops.api.store import Store
from solarops.config import get_site
from solarops.pipelines.replay import ReplayPaths, ReplayState

SITE = get_site("pvdaq_4")


def write_replay(live: Path) -> None:
    paths = ReplayPaths(live, live / "models")
    ReplayState(
        day=10,
        feature_set="weather_sensors",
        sites={SITE.id: {"start": "2022-03-01", "end": "2022-03-31"}},
        faults={
            SITE.id: {
                "kind": "dead_inverter",
                "start": "2022-03-05",
                "end": "2022-03-07",
                "loss": 0.0,
                "rate_pct_per_day": 0.0,
                "hours": [],
            }
        },
    ).save(paths.state)
    pd.DataFrame(
        {
            "site": [SITE.id, SITE.id, SITE.id],
            "kind": ["snow", "dead_inverter", "partial_loss"],
            "start": ["2022-02-10", "2022-03-05", "2022-03-08"],
            "detected": ["2022-02-10", "2022-03-05", "2022-03-09"],
            "end": ["2022-02-12", "2022-03-07", None],
            "first_seen": ["2022-02-28", "2022-03-05", "2022-03-10"],
            "mean_ratio": [0.4, 0.0, 0.8],
            "lost_kwh_per_kwp": [2.0, 9.0, 1.0],
            "lost_kwh": [2.0, 9.0, 1.0],
        }
    ).to_csv(paths.alerts, index=False)
    # 20 days of hourly expected vs actual: a sunny bell from 15 to 23 UTC (Denver)
    index = pd.date_range("2022-02-20", periods=24 * 20, freq="h", tz="UTC")
    sun = np.clip(np.sin((index.hour - 14) / 10 * np.pi), 0, None)
    paths.expected(SITE.id).parent.mkdir(parents=True)
    pd.DataFrame(
        {
            "actual": 0.9 * sun,
            "expected": sun,
            "physics": sun,
            "clearsky": sun,
            "is_valid": True,
            "snowfall_cm": 0.0,
        },
        index=index,
    ).to_parquet(paths.expected(SITE.id))


@pytest.fixture
def live_client(tmp_path: Path) -> Iterator[TestClient]:
    write_replay(tmp_path / "live")
    store = Store(models=tmp_path, processed=tmp_path, monitoring=tmp_path, live=tmp_path / "live")
    app.dependency_overrides[get_store] = lambda: store
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


def test_live_reports_the_clock_alerts_and_test_faults(live_client: TestClient) -> None:
    body = live_client.get("/live").json()
    assert body["day"] == 10
    site = body["sites"][0]
    assert site["today"] == "2022-03-10" and site["days_total"] == 31 and not site["finished"]
    # history alerts (seen before the replay start) are not live news
    kinds = [a["kind"] for a in body["alerts"]]
    assert kinds == ["partial_loss", "dead_inverter"]  # newest first
    assert body["alerts"][0]["open"] and body["alerts"][0]["days_to_report"] == 2
    assert [a["replay_day"] for a in body["alerts"]] == [10, 5]
    assert body["alerts"][1]["lost_tnd"] == pytest.approx(9.0 * 0.341, abs=0.05)
    fault = body["test_faults"][0]
    assert fault["reached"] and fault["caught"]
    assert fault["days_to_report"] == 0 and fault["reported_as"] == "dead_inverter"


def test_live_daily_stops_at_the_virtual_today(live_client: TestClient) -> None:
    days = live_client.get("/live/daily", params={"site_id": SITE.id, "days": 5}).json()
    assert [d["date"] for d in days][-1] == "2022-03-10"
    assert len(days) == 5
    assert days[0]["ratio"] == pytest.approx(0.9)


def test_live_without_a_replay_is_404(tmp_path: Path) -> None:
    store = Store(models=tmp_path, processed=tmp_path, monitoring=tmp_path, live=None)
    app.dependency_overrides[get_store] = lambda: store
    with TestClient(app) as client:
        response = client.get("/live")
    app.dependency_overrides.clear()
    assert response.status_code == 404
    assert "run_replay" in response.json()["detail"]
