"""Tests for solarops.monitoring.cleaning (hand-checked cases, no network)."""

import pandas as pd

from solarops.monitoring.cleaning import (
    CleaningSettings,
    current_loss,
    every,
    never,
    recommend,
    rule,
    simulate,
    worth_cleaning,
)

S = CleaningSettings(
    tariff_tnd_per_kwh=0.25,
    visit_cost_tnd=60.0,
    rate=0.01,  # 1% per dry day
    max_loss=0.25,
    rain_reset_mm=5.0,
    forecast_days=7,
    payback_days=30,
)
DAYS = pd.date_range("2024-01-01", periods=100, freq="D")
ENERGY = pd.Series(40.0, index=DAYS)  # 40 kWh a day (a ~10 kWp system)
DRY = pd.Series(0.0, index=DAYS)


def test_worth_cleaning_threshold() -> None:
    # 0.20 x 40 kWh x 30 days x 0.25 TND = 60 TND = the visit cost
    assert worth_cleaning(0.20, 40, S)
    assert not worth_cleaning(0.19, 40, S)


def test_never_cleaning_loses_more_and_more_until_the_cap() -> None:
    result = simulate(ENERGY, DRY, S, never)
    # loss on day i = min(i%, 25%): sum over 100 days of the 40 kWh x loss
    expected = sum(40 * min(i * 0.01, 0.25) for i in range(100))
    assert abs(result["lost_kwh_per_year"] * 100 / 365.25 - expected) < 0.5
    assert result["cleanings_per_year"] == 0


def test_rain_washes_the_panels() -> None:
    rain = DRY.copy()
    rain.iloc[[30, 60, 90]] = 20.0
    assert (
        simulate(ENERGY, rain, S, never)["lost_kwh_per_year"]
        < simulate(ENERGY, DRY, S, never)["lost_kwh_per_year"]
    )


def test_rule_cleans_when_the_loss_pays_and_waits_for_forecast_rain() -> None:
    result = simulate(ENERGY, DRY, S, rule(use_forecast=False))
    assert result["cleanings"][0] == DAYS[20]  # loss reaches 20% on day 20
    rain = DRY.copy()
    rain.iloc[23] = 20.0  # rain 3 days after the loss pays: wait for it
    waited = simulate(ENERGY, rain, S, rule(use_forecast=True))
    assert DAYS[20] not in waited["cleanings"]


def test_fixed_schedule_cleans_on_its_days() -> None:
    result = simulate(ENERGY, DRY, S, every(30))
    assert result["cleanings"] == [DAYS[30], DAYS[60], DAYS[90]]


def test_current_loss_counts_dry_days_since_the_last_wash() -> None:
    rain = DRY.copy()
    rain.iloc[89] = 10.0
    assert abs(current_loss(rain, S) - 0.10) < 1e-9  # 10 dry days at 1%


def test_recommendation_actions() -> None:
    today = DAYS[50]
    no_rain = pd.Series(0.0, index=pd.date_range(today, periods=7, freq="D"))
    assert recommend(0.22, 40, no_rain, S, today)["action"] == "clean_now"
    rain = no_rain.copy()
    rain.iloc[3] = 12.0
    assert recommend(0.22, 40, rain, S, today)["action"] == "wait_for_rain"
    later = recommend(0.10, 40, no_rain, S, today)
    assert later["action"] == "not_yet"
    assert later["worth_it_from"] == (today + pd.Timedelta(days=10)).date().isoformat()


def test_no_date_when_cleaning_never_pays() -> None:
    today = DAYS[50]
    no_rain = pd.Series(0.0, index=pd.date_range(today, periods=7, freq="D"))
    advice = recommend(0.05, 5, no_rain, S, today)  # 5 kWh a day: a dull winter
    assert advice["action"] == "not_yet"
    assert advice["worth_it_from"] is None
