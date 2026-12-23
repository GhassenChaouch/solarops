"""Sales quote for a home system: yearly yield, STEG bill before/after, payback.

    yield    pvlib (the same simulation as the Tunisian sites, Phase 2) on several years of
             ERA5 weather from Open-Meteo: mean year, a bad year (P90), month by month
    bill     STEG residential bands (configs/estimate.yaml), monthly, net metering: the
             solar kWh offset consumption and a surplus is credited to the next months
    payback  net price (price - PROSOL subsidy) / first-year bill saving

Plain functions: the API calls them, a notebook or a sales tool could too.
"""

from datetime import UTC, date, datetime
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd
import yaml

from solarops.config import CONFIG_DIR, Site
from solarops.ingestion import openmeteo
from solarops.ingestion.simulate import simulate_power


@lru_cache
def load_estimate_config() -> dict[str, Any]:
    return yaml.safe_load((CONFIG_DIR / "estimate.yaml").read_text())


def monthly_bill_tnd(kwh: float, cfg: dict[str, Any] | None = None) -> float:
    """Energy part of one month's STEG bill (TND, excl. taxes and fixed fees)."""
    steg = (cfg or load_estimate_config())["steg"]
    kwh = max(kwh, 0.0)
    if kwh == 0:
        return 0.0
    bands = [(np.inf if top is None else float(top), price / 1000) for top, price in steg["bands"]]
    if steg["billing"] == "whole":
        price = next(p for top, p in bands if kwh <= top)
        return kwh * price
    total, bottom = 0.0, 0.0
    for top, price in bands:
        total += max(min(kwh, top) - bottom, 0.0) * price
        bottom = top
    return total


def yearly_bills(
    consumption_kwh: list[float], production_kwh: list[float], cfg: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Bills over one year (12 months), without and with solar (net metering)."""
    cfg = cfg or load_estimate_config()
    carry = cfg["steg"]["credit_carry_over"]
    credit, before, after, billed = 0.0, [], [], []
    for used, made in zip(consumption_kwh, production_kwh, strict=True):
        net = used - made - credit
        credit = max(-net, 0.0) if carry else 0.0
        billed.append(max(net, 0.0))
        before.append(monthly_bill_tnd(used, cfg))
        after.append(monthly_bill_tnd(max(net, 0.0), cfg))
    return {
        "bill_before_tnd": round(sum(before), 1),
        "bill_after_tnd": round(sum(after), 1),
        "billed_kwh_after": [round(x, 1) for x in billed],
        "credit_lost_kwh": round(credit, 1),
    }


def simulated_yield(site: Site, years: int, today: date | None = None) -> pd.DataFrame:
    """Monthly energy (kWh) of the system for each of the last `years` complete years."""
    last = (today or datetime.now(UTC).date()).year - 1
    weather = openmeteo.fetch_archive(site, date(last - years + 1, 1, 1), date(last, 12, 31))
    power = simulate_power(weather.fillna({"wind_speed_ms": 1.0}), site)["ac_power_w"]
    local = power.tz_convert(site.timezone)
    table = pd.DataFrame(
        {"kwh": local.to_numpy() / 1000, "year": local.index.year, "month": local.index.month}
    )
    monthly = table.pivot_table(index="year", columns="month", values="kwh", aggfunc="sum")
    # the last UTC hours of Dec 31 fall in the next local year: keep complete years only
    return monthly.loc[last - years + 1 : last]


def quote(
    site: Site,
    consumption_kwh: list[float],
    price_tnd: float | None = None,
    subsidy_tnd: float | None = None,
    today: date | None = None,
) -> dict[str, Any]:
    """Everything a sales quote needs, for a system described by `site`."""
    if len(consumption_kwh) not in (1, 12):
        raise ValueError("give 1 (every month) or 12 monthly consumptions in kWh")
    if any(c < 0 for c in consumption_kwh):
        raise ValueError("consumption can't be negative")
    cfg = load_estimate_config()
    consumption = list(consumption_kwh) * (12 // len(consumption_kwh))

    monthly = simulated_yield(site, cfg["yield"]["years"], today)
    yearly = monthly.sum(axis=1)
    mean_month = monthly.mean(axis=0)
    p90 = float(yearly.mean() - 1.2816 * yearly.std(ddof=1)) if len(yearly) > 1 else None

    bills = yearly_bills(consumption, mean_month.tolist(), cfg)
    saving = bills["bill_before_tnd"] - bills["bill_after_tnd"]
    system = cfg["system"]
    price = price_tnd if price_tnd is not None else system["price_tnd_per_kwp"] * site.capacity_kwp
    if subsidy_tnd is None:
        subsidy_tnd = min(system["subsidy_share"] * price, system["subsidy_cap_tnd"])
    net_price = price - subsidy_tnd

    life = cfg["yield"]["lifetime_years"]
    decay = 1 - cfg["yield"]["degradation_pct_per_year"] / 100
    yearly_saving = [
        bill_saving(consumption, (mean_month * decay**year).tolist(), cfg) for year in range(life)
    ]
    lifetime_saving = sum(yearly_saving)
    return {
        "capacity_kwp": site.capacity_kwp,
        "weather_years": [int(y) for y in yearly.index],
        "yearly_kwh": round(float(yearly.mean()), 0),
        "yearly_kwh_p90": None if p90 is None else round(p90, 0),
        "specific_yield_kwh_per_kwp": round(float(yearly.mean()) / site.capacity_kwp, 0),
        # size that produces the yearly consumption: beyond it, net-metering credit is lost
        "suggested_kwp": round(sum(consumption) / (float(yearly.mean()) / site.capacity_kwp), 1),
        "monthly_kwh": [round(float(v), 1) for v in mean_month],
        "consumption_kwh": [round(c, 1) for c in consumption],
        "solar_share_of_consumption": round(min(float(yearly.mean()) / sum(consumption), 1.0), 3)
        if sum(consumption)
        else None,
        **bills,
        "saving_tnd_per_year": round(saving, 1),
        "price_tnd": round(price, 0),
        "subsidy_tnd": round(subsidy_tnd, 0),
        "net_price_tnd": round(net_price, 0),
        "payback_years": round(net_price / saving, 1) if saving > 0 else None,
        "lifetime_years": life,
        "lifetime_saving_tnd": round(lifetime_saving, 0),
        "yearly_saving_tnd": [round(s, 0) for s in yearly_saving],
        "assumptions": {
            "billing": cfg["steg"]["billing"],
            "tariff_bands_millimes": cfg["steg"]["bands"],
            "degradation_pct_per_year": cfg["yield"]["degradation_pct_per_year"],
            "note": "today's tariffs, no price increase; energy part of the bill only "
            "(fixed fees and taxes unchanged by solar are left out)",
        },
    }


def bill_saving(consumption: list[float], production: list[float], cfg: dict[str, Any]) -> float:
    bills = yearly_bills(consumption, production, cfg)
    return bills["bill_before_tnd"] - bills["bill_after_tnd"]
