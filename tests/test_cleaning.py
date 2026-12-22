"""Tests for solarops.monitoring.cleaning (hand-checked cases, no network)."""

from dataclasses import replace

import pandas as pd

from solarops.monitoring.cleaning import (
    CleaningSettings,
    current_loss,
    every,
    never,
    recommend,
    rule,
    simulate,
    trigger_loss,
    worth_cleaning,
)

S = CleaningSettings(
    tariff_tnd_per_kwh=0.25,
    visit_cost_tnd=60.0,
    rate=0.01,  # 1% per dry day
    max_loss=0.5,
    rain_reset_mm=5.0,
    forecast_days=7,
)
DAYS = pd.date_range("2024-01-01", periods=100, freq="D")
ENERGY = pd.Series(40.0, index=DAYS)  # 40 kWh a day (a ~10 kWp system)
DRY = pd.Series(0.0, index=DAYS)
# L* = sqrt(2 x 60 TND x 0.01 / (40 kWh x 0.25 TND)) = sqrt(0.12) = 0.3464
L_STAR = 0.12**0.5


def test_trigger_is_the_economic_order_quantity() -> None:
    assert abs(trigger_loss(40, S) - L_STAR) < 1e-12
    assert worth_cleaning(0.35, 40, S)
    assert not worth_cleaning(0.34, 40, S)


def test_cleaning_at_the_trigger_minimizes_the_cost_per_day() -> None:
    # cleaning every T days: 60/T in visits + 40 x 0.25 x 0.01 x T / 2 in dirt, per day
    def cost(t: float) -> float:
        return 60 / t + 40 * 0.25 * 0.01 * t / 2

    best = min(range(5, 100), key=cost)
    assert best in (34, 35)  # = L* / rate = 34.6 days


def test_no_trigger_when_it_is_above_the_cap() -> None:
    capped = replace(S, max_loss=0.25)  # L* = 0.35 > 0.25: a dirty panel costs less
    assert trigger_loss(40, capped) is None
    assert not worth_cleaning(0.25, 40, capped)
    assert trigger_loss(0, S) is None


def test_never_cleaning_loses_more_and_more_until_the_cap() -> None:
    capped = replace(S, max_loss=0.25)
    result = simulate(ENERGY, DRY, capped, never)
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


def test_rule_cleans_at_the_trigger_and_waits_for_forecast_rain() -> None:
    result = simulate(ENERGY, DRY, S, rule(use_forecast=False))
    assert result["cleanings"][:2] == [DAYS[35], DAYS[70]]  # loss reaches 35% on day 35
    rain = DRY.copy()
    rain.iloc[38] = 20.0  # rain 3 days after the trigger: wait for it
    waited = simulate(ENERGY, rain, S, rule(use_forecast=True))
    assert DAYS[35] not in waited["cleanings"]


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
    assert recommend(0.36, 40, no_rain, S, today)["action"] == "clean_now"
    rain = no_rain.copy()
    rain.iloc[3] = 12.0
    assert recommend(0.36, 40, rain, S, today)["action"] == "wait_for_rain"
    later = recommend(0.10, 40, no_rain, S, today)
    assert later["action"] == "not_yet"
    # 0.10 + 25 days x 1% = 0.35 >= 0.3464
    assert later["worth_it_from"] == (today + pd.Timedelta(days=25)).date().isoformat()


def test_no_date_when_cleaning_never_pays() -> None:
    today = DAYS[50]
    no_rain = pd.Series(0.0, index=pd.date_range(today, periods=7, freq="D"))
    advice = recommend(0.05, 5, no_rain, S, today)  # 5 kWh a day: L* = 0.98 > cap
    assert advice["action"] == "not_yet"
    assert advice["worth_it_from"] is None
