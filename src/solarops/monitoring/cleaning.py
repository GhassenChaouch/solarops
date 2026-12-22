"""Cleaning advice: clean only when the energy saved pays for the visit.

Soiling model (day by day): the loss grows by `rate` % of output each dry day, up to a
cap; a day with >= rain_reset_mm of rain, or a cleaning, sets it back to 0.

Rule ("rain-aware"), checked every morning:
  - if a washing rain is forecast within `forecast_days`: wait, the rain is free;
  - else clean once the loss reaches the economic threshold

        L* = sqrt(2 x C x r / (E x p))

    C = visit cost (TND), r = soiling rate (per day), E = recent daily energy (kWh),
    p = value of a kWh (TND). Why: cleaning every T days costs C/T per day in visits plus,
    on average, E x p x r x T / 2 per day in dirt; the T that minimizes the sum is
    sqrt(2C / (E p r)), reached when the loss is r x T = L* (the "economic order quantity"
    formula). If L* is above the cap, a panel at the cap costs less than any cleaning
    cycle: never clean, wait for rain.
    A first version compared "clean today" with "never clean again"; that over-cleans
    (it ignores that you could also clean later) and lost money on cheap visits.

The backtest replays real daily weather (2017-2025) for the Tunisian sites with simulated
production, and compares: never clean, fixed schedules, the rule without forecast, and
the rule with a 7-day rain forecast (real future rain as a perfect forecast).

Money values come from configs/monitoring.yaml (sourced estimates, see the comments).
"""

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd

from solarops.config import Site, data_path
from solarops.monitoring.signals import load_monitoring_config, local_dates


@dataclass(frozen=True)
class CleaningSettings:
    tariff_tnd_per_kwh: float
    visit_cost_tnd: float
    rate: float  # fraction of output lost per dry day
    max_loss: float
    rain_reset_mm: float
    forecast_days: int


def settings_for(site: Site, rate_pct_per_day: float | None = None) -> CleaningSettings:
    """Settings for one site; the soiling rate is the site override, the default, or given."""
    cfg = load_monitoring_config()["cleaning"]
    if rate_pct_per_day is None:
        rate_pct_per_day = cfg["site_soiling_rate_pct_per_day"].get(
            site.id, cfg["soiling_rate_pct_per_day"]
        )
    return CleaningSettings(
        tariff_tnd_per_kwh=cfg["tariff_tnd_per_kwh"],
        visit_cost_tnd=cfg["cost_fixed_tnd"] + cfg["cost_per_kwp_tnd"] * site.capacity_kwp,
        rate=rate_pct_per_day / 100,
        max_loss=cfg["max_loss_pct"] / 100,
        rain_reset_mm=cfg["rain_reset_mm"],
        forecast_days=cfg["forecast_days"],
    )


def trigger_loss(daily_energy_kwh: float, s: CleaningSettings) -> float | None:
    """Soiling loss at which cleaning pays (L*), or None if it never pays (L* above cap)."""
    value_per_day = daily_energy_kwh * s.tariff_tnd_per_kwh
    if value_per_day <= 0:
        return None
    threshold = float(np.sqrt(2 * s.visit_cost_tnd * s.rate / value_per_day))
    return threshold if threshold <= s.max_loss else None


def worth_cleaning(loss: float, daily_energy_kwh: float, s: CleaningSettings) -> bool:
    """Has the loss reached the economic threshold?"""
    threshold = trigger_loss(daily_energy_kwh, s)
    return threshold is not None and loss >= threshold - 1e-12


def rain_coming(rain_forecast_mm: pd.Series | np.ndarray, s: CleaningSettings) -> bool:
    return bool((np.asarray(rain_forecast_mm)[: s.forecast_days] >= s.rain_reset_mm).any())


# A policy sees (day position, current loss, energy so far, rain so far + forecast window)
Policy = Callable[[int, float, np.ndarray, np.ndarray, CleaningSettings], bool]


def never(i, loss, energy, rain, s) -> bool:
    return False


def every(days: int) -> Policy:
    def policy(i, loss, energy, rain, s) -> bool:
        return i > 0 and i % days == 0

    return policy


def rule(use_forecast: bool) -> Policy:
    def policy(i, loss, energy, rain, s) -> bool:
        if use_forecast and rain_coming(rain[i : i + s.forecast_days], s):
            return False
        recent = energy[max(0, i - 14) : i]
        typical = float(recent.mean()) if len(recent) else float(energy[i])
        return worth_cleaning(loss, typical, s)

    return policy


def simulate(
    energy_kwh: pd.Series, rain_mm: pd.Series, s: CleaningSettings, policy: Policy
) -> dict[str, Any]:
    """Replay the days: loss, cleanings and money for one policy.

    The policy may only read energy before today; the rain array is passed whole, and only
    the forecast rule looks ahead, within its forecast window.
    """
    energy = energy_kwh.to_numpy(dtype=float)
    rain = rain_mm.reindex(energy_kwh.index).fillna(0).to_numpy(dtype=float)
    loss, lost_kwh, cleanings = 0.0, 0.0, []
    for i in range(len(energy)):
        if loss > 0 and policy(i, loss, energy, rain, s):
            loss = 0.0
            cleanings.append(energy_kwh.index[i])
        lost_kwh += energy[i] * loss
        loss = 0.0 if rain[i] >= s.rain_reset_mm else min(loss + s.rate, s.max_loss)
    years = len(energy) / 365.25
    cost = len(cleanings) * s.visit_cost_tnd
    lost_tnd = lost_kwh * s.tariff_tnd_per_kwh
    return {
        "cleanings_per_year": round(len(cleanings) / years, 2),
        "lost_kwh_per_year": round(lost_kwh / years, 1),
        "lost_pct": round(100 * lost_kwh / energy.sum(), 2),
        "cleaning_tnd_per_year": round(cost / years, 1),
        "lost_tnd_per_year": round(lost_tnd / years, 1),
        "total_tnd_per_year": round((cost + lost_tnd) / years, 1),
        "cleanings": cleanings,
    }


def daily_energy_and_rain(site: Site) -> tuple[pd.Series, pd.Series]:
    """Daily energy (kWh, from data/processed) and rain (mm) per local day."""
    df = pd.read_parquet(
        data_path("processed") / f"{site.id}.parquet", columns=["ac_power_w", "precip_mm"]
    )
    daily = df.groupby(local_dates(df.index, site)).sum(min_count=1)
    daily.index = pd.DatetimeIndex(daily.index, name="date")
    return daily["ac_power_w"].fillna(0) / 1000, daily["precip_mm"].fillna(0)


def backtest(
    site: Site, rate_pct_per_day: float | None = None, visit_cost_tnd: float | None = None
) -> pd.DataFrame:
    """Every strategy for one site; one row per strategy, cost in TND/year.
    `visit_cost_tnd` overrides the configured visit cost (for sensitivity runs)."""
    s = settings_for(site, rate_pct_per_day)
    if visit_cost_tnd is not None:
        s = replace(s, visit_cost_tnd=visit_cost_tnd)
    energy, rain = daily_energy_and_rain(site)
    strategies: dict[str, Policy] = {"never clean": never}
    for days in load_monitoring_config()["cleaning"]["fixed_intervals_days"]:
        strategies[f"every {days} days"] = every(days)
    strategies["rule, no forecast"] = rule(use_forecast=False)
    strategies["rule + 7-day rain forecast"] = rule(use_forecast=True)
    rows = []
    for name, policy in strategies.items():
        result = simulate(energy, rain, s, policy)
        result.pop("cleanings")
        rows.append({"site": site.id, "strategy": name, **result})
    out = pd.DataFrame(rows)
    never_cost = out.loc[out["strategy"] == "never clean", "total_tnd_per_year"].iloc[0]
    out["saving_vs_never_tnd_per_year"] = (never_cost - out["total_tnd_per_year"]).round(1)
    return out


def current_loss(rain_mm: pd.Series, s: CleaningSettings, last_cleaning=None) -> float:
    """Estimated soiling today: rate x dry days since the last washing rain or cleaning."""
    wet = rain_mm[rain_mm >= s.rain_reset_mm].index
    last_wash = wet.max() if len(wet) else rain_mm.index[0]
    if last_cleaning is not None and last_cleaning > last_wash:
        last_wash = last_cleaning
    dry_days = (rain_mm.index[-1] - last_wash).days
    return min(dry_days * s.rate, s.max_loss)


def recommend(
    loss: float,
    recent_daily_energy_kwh: float,
    rain_forecast_mm: pd.Series,
    s: CleaningSettings,
    today: pd.Timestamp,
) -> dict[str, Any]:
    """Advice for one site today: clean now, wait for the forecast rain, or not yet (with the
    date when it would pay, if no rain comes)."""
    threshold = trigger_loss(recent_daily_energy_kwh, s)
    base = {
        "date": today.date().isoformat(),
        "soiling_loss_pct": round(100 * loss, 2),
        "clean_at_loss_pct": None if threshold is None else round(100 * threshold, 2),
        "visit_cost_tnd": round(s.visit_cost_tnd, 1),
    }
    wet = rain_forecast_mm[rain_forecast_mm >= s.rain_reset_mm]
    if len(wet) and (wet.index[0] - today).days < s.forecast_days:
        return {
            **base,
            "action": "wait_for_rain",
            "reason": f"{wet.iloc[0]:.0f} mm of rain forecast on {wet.index[0].date()}",
        }
    if worth_cleaning(loss, recent_daily_energy_kwh, s):
        return {**base, "action": "clean_now", "reason": "the energy saved pays for the visit"}
    if threshold is None:
        reason = "cleaning costs more than the dirt at any level, with the current production"
        return {**base, "action": "not_yet", "reason": reason, "worth_it_from": None}
    days = int(np.ceil((threshold - loss) / s.rate - 1e-9))
    when = (today + pd.Timedelta(days=days)).date().isoformat()
    reason = (
        f"loss below the {100 * threshold:.1f}% that pays a visit; clean from {when} if no rain"
    )
    return {**base, "action": "not_yet", "reason": reason, "worth_it_from": when}
