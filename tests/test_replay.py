"""Replay simulator and Prefect flows (Phase 8). No network, no real data."""

from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from solarops.config import get_site
from solarops.pipelines import flows, replay
from solarops.pipelines.replay import (
    ALERT_COLUMNS,
    ReplayPaths,
    ReplayState,
    load_pipeline_config,
)

SITE = "pvdaq_4"  # Denver, UTC-7: local days differ from UTC days


def state(day: int = 0) -> ReplayState:
    return ReplayState(
        day=day,
        feature_set="weather_sensors",
        sites={SITE: {"start": "2022-03-01", "end": "2022-03-03"}},
    )


def test_clock_gives_each_day_once_then_stops(tmp_path: Path) -> None:
    paths = ReplayPaths(tmp_path / "live", tmp_path / "models")
    state().save(paths.state)
    seen = [replay.advance_clock(paths).today(SITE) for _ in range(4)]
    assert seen == [date(2022, 3, 1), date(2022, 3, 2), date(2022, 3, 3), None]
    assert state(0).today(SITE) is None  # nothing replayed yet
    assert ReplayState.load(paths.state).day == 4


def hourly(first: str, days: int) -> pd.DataFrame:
    index = pd.date_range(first, periods=24 * days, freq="h", tz="UTC")
    return pd.DataFrame({"ac_power_w": 1.0}, index=index)


def test_rows_of_a_local_day_and_the_replay_window() -> None:
    site = get_site(SITE)
    df = hourly("2022-03-01", 10)
    day = replay.rows_between(df, site, date(2022, 3, 3), date(2022, 3, 3))
    assert len(day) == 24
    # bins end on the hour: the local day 2022-03-03 ends at 07:00 UTC the next day
    assert day.index[-1] == pd.Timestamp("2022-03-04 07:00", tz="UTC")
    first, last = replay.replay_window(df, site, days=3)
    assert last - first == timedelta(days=2)
    assert replay.local_midnight_utc(date(2022, 3, 3), site) == pd.Timestamp(
        "2022-03-03 07:00", tz="UTC"
    )


def test_replay_model_never_sees_the_replay_days(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, pd.DataFrame] = {}

    def fake_train_final(df: pd.DataFrame, site: Any, feature_set: str) -> tuple[None, dict]:
        seen["df"] = df
        return None, {}

    monkeypatch.setattr(replay, "train_final", fake_train_final)
    df = hourly("2022-01-01", 60).assign(is_valid=True)
    before = pd.Timestamp("2022-02-01", tz="UTC")
    monkeypatch.setattr(replay, "target_kw_per_kwp", lambda d, s: d["ac_power_w"])
    monkeypatch.setattr(replay, "clearsky_kw_per_kwp", lambda i, s: pd.Series(1.0, index=i))
    _, info = replay.train_replay_model(df, get_site(SITE), "weather_sensors", before)
    assert seen["df"].index.max() < before
    assert info["trained_before"] == str(before)


def test_planned_fault_starts_where_there_is_data(monkeypatch: pytest.MonkeyPatch) -> None:
    site = get_site(SITE)
    start = date(2022, 3, 1)
    # data only from day 60 of the replay on: earlier days are a gap
    available = {start + timedelta(days=d) for d in range(60, 200)}
    monkeypatch.setattr(replay, "productive_hours", lambda pred, site: [10, 11, 12])
    for seed in range(5):
        event = replay.plan_fault(
            start, pd.DataFrame(), site, np.random.default_rng(seed), available
        )
        assert event.start.date() >= start + timedelta(days=60)
        assert event.kind in replay.KINDS


def found(kind: str, start: str, detected: str, end: str | None = None) -> dict[str, Any]:
    return {
        "start": pd.Timestamp(start),
        "detected": pd.Timestamp(detected),
        "end": pd.Timestamp(end) if end else pd.NaT,
        "kind": kind,
        "reference": 1.0,
        "mean_ratio": 0.7,
        "lost_kwh_per_kwp": 2.0,
    }


def merge(log: pd.DataFrame, alerts: list[dict], today: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    return replay.merge_alerts(
        log, pd.DataFrame(alerts), SITE, date.fromisoformat(today), 10.0, max_age_days=7
    )


def test_a_new_alert_is_logged_once_and_its_cause_refined() -> None:
    empty = pd.DataFrame(columns=ALERT_COLUMNS)
    log, new = merge(empty, [found("partial_loss", "2022-05-19", "2022-05-20")], "2022-05-20")
    assert len(new) == 1 and new.iloc[0]["first_seen"] == pd.Timestamp("2022-05-20")
    assert new.iloc[0]["lost_kwh"] == 20.0  # per kWp x 10 kWp
    # next day: same problem, cause refined, start estimate moved by a day
    log, new = merge(log, [found("shading", "2022-05-18", "2022-05-20")], "2022-05-21")
    assert new.empty
    assert list(log["kind"]) == ["shading"]
    assert log.iloc[0]["first_seen"] == pd.Timestamp("2022-05-20")


def test_old_rediscovered_events_are_not_news_and_directions_stay_apart() -> None:
    empty = pd.DataFrame(columns=ALERT_COLUMNS)
    _, new = merge(empty, [found("snow", "2022-01-01", "2022-01-02", "2022-01-09")], "2022-03-10")
    assert new.empty  # detected 2 months ago: the moving window rediscovering the past
    log, _ = merge(empty, [found("soiling", "2022-03-01", "2022-03-09")], "2022-03-10")
    log, new = merge(log, [found("over_performance", "2022-03-05", "2022-03-10")], "2022-03-10")
    assert len(new) == 1 and len(log) == 2  # a gain is not the same alert as a loss


def test_a_redetection_updates_only_the_closest_alert() -> None:
    empty = pd.DataFrame(columns=ALERT_COLUMNS)
    log, _ = merge(
        empty, [found("partial_loss", "2022-03-01", "2022-03-02", "2022-03-10")], "2022-03-02"
    )
    log, _ = merge(log, [found("partial_loss", "2022-03-12", "2022-03-13")], "2022-03-13")
    log, new = merge(log, [found("soiling", "2022-03-11", "2022-03-13")], "2022-03-14")
    assert new.empty and len(log) == 2
    first, second = log.sort_values("start").to_dict("records")
    assert first["kind"] == "partial_loss" and first["end"] == pd.Timestamp("2022-03-10")
    assert second["kind"] == "soiling" and second["start"] == pd.Timestamp("2022-03-12")


def test_training_runs_the_stages_in_pipeline_order() -> None:
    stages = flows.pipeline_stages()
    assert stages[-2:] == ["train", "monitor"]
    assert all(s.startswith("build@") for s in stages[:-2])
    assert len(stages) == 12


@pytest.fixture(scope="module")
def prefect_harness():
    """A throwaway Prefect server: the flow runs do not touch the user's Prefect data."""
    from prefect.testing.utilities import prefect_test_harness

    with prefect_test_harness(server_startup_timeout=120):
        yield


def test_daily_monitoring_keeps_going_when_one_site_fails(
    prefect_harness: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = ReplayPaths(tmp_path / "live", tmp_path / "models")
    two_sites = ReplayState(
        day=0,
        feature_set="weather_sensors",
        sites={
            "pvdaq_4": {"start": "2022-03-01", "end": "2022-12-31"},
            "pvdaq_1423": {"start": "2022-03-01", "end": "2022-12-31"},
        },
    )
    two_sites.save(paths.state)
    alert = pd.DataFrame(
        [
            {
                "site": "pvdaq_4",
                "kind": "dead_inverter",
                "start": pd.Timestamp("2022-03-01"),
                "lost_kwh": 4.0,
            }
        ]
    )

    def fake_ingest(p: Any, s: Any, site_id: str) -> pd.DataFrame:
        if site_id == "pvdaq_1423":
            raise ValueError("logger upload is corrupt")
        return hourly("2022-03-01", 1)

    monkeypatch.setattr(ReplayPaths, "from_config", classmethod(lambda cls: paths))
    monkeypatch.setattr(replay, "ingest_batch", fake_ingest)
    monkeypatch.setattr(replay, "score_batch", lambda p, s, site_id, b: b)
    monkeypatch.setattr(replay, "detect_alerts", lambda p, s, site_id: alert)

    summary = flows.daily_monitoring()
    assert summary["day"] == 1
    assert summary["new_alerts"] == 1
    assert summary["sites"]["pvdaq_4"].startswith("2022-03-01: 24 hours")
    assert "corrupt" in summary["sites"]["pvdaq_1423"]


def test_served_deployments_and_their_schedules() -> None:
    """What scripts/serve_flows.py serves: names, cron and time zone, the Docker options."""
    from solarops.pipelines.flows import deployments

    served = {d.name: d for d in deployments()}
    assert set(served) == {"daily", "fast-forward", "restart", "monthly"}
    daily = served["daily"].schedules[0].schedule
    assert daily.cron == "0 6 * * *" and daily.timezone == "Africa/Tunis"
    assert served["restart"].parameters == {"track": True}

    container = {d.name: d for d in deployments(with_training=False, track=False)}
    assert "monthly" not in container
    assert container["restart"].parameters == {"track": False}


def test_the_prefect_server_can_compute_the_schedule_dates() -> None:
    """Prefect 3.9.9 + whenever 0.10.5 on Python 3.12 failed on every cron schedule
    ("tzinfo must be of type ZoneInfo"); whenever 0.11 fixed it. Found by running in Docker.
    """
    from prefect.server.schemas.schedules import CronSchedule

    tz = load_pipeline_config()["schedules"]["timezone"]
    dates = list(CronSchedule(cron="0 6 * * *", timezone=tz)._get_dates_generator(n=2))
    assert len(dates) == 2
    assert all(d.hour == 6 and d.utcoffset().total_seconds() == 3600 for d in dates)
