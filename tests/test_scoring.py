"""Tests for solarops.monitoring.scoring (synthetic data, no network)."""

import pandas as pd

from monitoring_data import SITE, healthy
from solarops.monitoring.faults import FaultEvent
from solarops.monitoring.scoring import candidate_starts, score_event, summarize
from solarops.monitoring.signals import daily_signal

START = pd.Timestamp("2024-04-01")
NO_SNOW = pd.Series(0.0, index=pd.date_range("2024-01-01", periods=400, freq="D"))


def test_candidate_windows_fit_inside_the_data() -> None:
    daily = daily_signal(healthy(days=200), SITE)
    starts = candidate_starts(daily, before=60, span=40)
    assert starts[0] == daily.index[60]
    assert starts[-1] == daily.index[-40]


def test_a_detected_fault_is_scored_with_delay_and_cause() -> None:
    event = FaultEvent("partial_loss", START, START + pd.Timedelta(days=20), loss=0.4)
    row = score_event(healthy(days=200), SITE, event, NO_SNOW, START + pd.Timedelta(days=50))
    assert row["detected"]
    assert row["delay_days"] <= 2
    assert row["predicted_kind"] == "partial_loss"
    assert row["false_alerts"] == 0


def test_a_tiny_fault_is_missed() -> None:
    event = FaultEvent("partial_loss", START, START + pd.Timedelta(days=5), loss=0.02)
    row = score_event(healthy(days=200), SITE, event, NO_SNOW, START + pd.Timedelta(days=35))
    assert not row["detected"]


def test_summary_rates() -> None:
    results = pd.DataFrame(
        {
            "feature_set": "weather",
            "kind": ["partial_loss", "partial_loss"],
            "detected": [True, False],
            "delay_days": [1.0, float("nan")],
            "predicted_kind": ["partial_loss", None],
            "false_alerts": [1, 0],
            "clean_alerts": [0, 1],
            "zone_days": [365, 365],
        }
    )
    row = summarize(results).loc[("weather", "partial_loss")]
    assert row["recall"] == 0.5
    assert row["precision"] == 0.5
    assert row["cause_accuracy"] == 1.0
    assert row["false_alarms_per_year"] == 0.5
