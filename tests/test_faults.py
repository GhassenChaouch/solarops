"""Tests for fault injection and detection (synthetic data, no network)."""

import numpy as np
import pandas as pd

from monitoring_data import SITE, healthy
from solarops.monitoring.faults import FaultEvent, apply_fault, detect
from solarops.monitoring.signals import local_dates, local_hours

START = pd.Timestamp("2024-04-01")


def test_injection_changes_only_the_fault_hours() -> None:
    pred = healthy(days=120)
    event = FaultEvent("shading", START, START + pd.Timedelta(days=10), loss=0.5, hours=(8,))
    faulty = apply_fault(pred, SITE, event)
    dates = pd.DatetimeIndex(local_dates(pred.index, SITE))
    hit = (dates >= event.start) & (dates < event.end) & (local_hours(pred.index, SITE) == 8)
    assert np.allclose(faulty.loc[hit, "actual"], pred.loc[hit, "actual"] * 0.5)
    assert np.allclose(faulty.loc[~hit, "actual"], pred.loc[~hit, "actual"])
    assert faulty["expected"].equals(pred["expected"])


def test_soiling_injection_grows_each_day() -> None:
    pred = healthy(days=150, noise=0.0)
    event = FaultEvent("soiling", START, START + pd.Timedelta(days=30), rate_pct_per_day=1.0)
    faulty = apply_fault(pred, SITE, event)
    ratio = (
        (faulty["actual"] / pred["actual"])
        .groupby(pd.DatetimeIndex(local_dates(pred.index, SITE)))
        .mean()
    )
    assert np.isclose(ratio[START], 0.99)
    assert np.isclose(ratio[START + pd.Timedelta(days=9)], 0.90)
    assert np.isclose(ratio[START + pd.Timedelta(days=30)], 1.0)  # cleaned


def test_healthy_series_raises_no_alert() -> None:
    for seed in range(5):
        assert detect(healthy(days=300, seed=seed), SITE).empty


def detected_kind(event: FaultEvent, days: int = 200) -> pd.DataFrame:
    """Alerts from the fault start on (earlier ones would be noise, tested separately)."""
    faulty = apply_fault(healthy(days=days), SITE, event)
    alerts = detect(faulty, SITE)
    return alerts[alerts["detected"] >= event.start].reset_index(drop=True)


def test_dead_inverter_is_detected_the_same_day() -> None:
    alerts = detected_kind(FaultEvent("dead_inverter", START, START + pd.Timedelta(days=3)))
    assert len(alerts) == 1
    a = alerts.iloc[0]
    assert a["kind"] == "dead_inverter"
    assert a["detected"] == START
    assert a["end"] == START + pd.Timedelta(days=3)  # exclusive: first healthy day


def test_partial_loss_is_detected_quickly_and_classified() -> None:
    alerts = detected_kind(
        FaultEvent("partial_loss", START, START + pd.Timedelta(days=40), loss=0.3)
    )
    assert len(alerts) == 1
    a = alerts.iloc[0]
    assert a["kind"] == "partial_loss"
    assert (a["detected"] - START).days <= 2
    assert abs(a["mean_ratio"] - 0.7) < 0.05


def test_morning_shading_is_classified_as_shading() -> None:
    event = FaultEvent("shading", START, START + pd.Timedelta(days=60), loss=0.7, hours=(8, 9))
    alerts = detected_kind(event)
    assert len(alerts) >= 1
    assert alerts.iloc[0]["kind"] == "shading"


def test_gradual_soiling_is_classified_as_soiling() -> None:
    event = FaultEvent("soiling", START, START + pd.Timedelta(days=60), rate_pct_per_day=0.5)
    alerts = detected_kind(event)
    assert len(alerts) >= 1
    assert alerts.iloc[0]["kind"] == "soiling"


def test_over_performance_is_flagged() -> None:
    pred = healthy(days=200)
    later = pred.index >= pd.Timestamp("2024-05-01", tz="UTC")
    pred.loc[later, "actual"] *= 1.2  # e.g. a drifting sensor
    alerts = detect(pred, SITE)
    assert alerts.iloc[0]["kind"] == "over_performance"


def test_loss_right_after_snowfall_is_snow() -> None:
    event = FaultEvent("dead_inverter", START, START + pd.Timedelta(days=2))
    faulty = apply_fault(healthy(days=200), SITE, event)
    snow = pd.Series(0.0, index=pd.date_range("2024-01-01", periods=200, freq="D"))
    snow[START - pd.Timedelta(days=1)] = 15.0
    alerts = detect(faulty, SITE, snow)
    assert alerts[alerts["detected"] >= START].iloc[0]["kind"] == "snow"
