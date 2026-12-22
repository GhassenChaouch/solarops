"""Soiling: how fast dust lowers output, and how rain resets it.

Method (per site):
  1. Daily ratio measured / expected from the WEATHER-ONLY performance model. With the
     site's own irradiance sensor, the sensor gets dusty like the panels and the soiling
     cancels out of the ratio.
  2. Split the history into dry periods between washing rains (>= rain_reset_mm a day).
  3. In each long-enough dry period, fit a robust (Theil-Sen) slope of the ratio over the
     clear days only (on cloudy days the weather-only expectation is too noisy).
  4. Soiling rate = minus the median slope, in % of output per day; a bootstrap over the
     periods gives a 90% interval. The jump of the ratio across each rain is reported too:
     soiling should show as a recovery after rain.

Validated on injected soiling (known rate) before reading real results.
"""

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import theilslopes

from solarops.config import Site
from solarops.monitoring.signals import load_monitoring_config, local_dates


def dry_periods(rain_mm: pd.Series, reset_mm: float, min_days: int) -> list[tuple]:
    """(first, last) days of the periods between washing rains, at least `min_days` long."""
    rainy = rain_mm.fillna(0) >= reset_mm
    periods, start = [], None
    for day, wet in rainy.items():
        if wet:
            if start is not None and (day - start).days >= min_days:
                periods.append((start, day - pd.Timedelta(days=1)))
            start = day + pd.Timedelta(days=1)
        elif start is None:
            start = day
    if start is not None and (rainy.index[-1] - start).days + 1 >= min_days:
        periods.append((start, rainy.index[-1]))
    return periods


def period_slopes(daily: pd.DataFrame, rain_mm: pd.Series) -> pd.DataFrame:
    """One row per dry period: dates, clear days used, slope (%/day), recovery at its end."""
    cfg = load_monitoring_config()["soiling"]
    rows = []
    for first, last in dry_periods(rain_mm, cfg["rain_reset_mm"], cfg["min_dry_days"]):
        part = daily.loc[first:last]
        clear = part.loc[part["clear"].fillna(False).astype(bool), "ratio"].dropna()
        if len(clear) < cfg["min_clear_days"]:
            continue
        days = (clear.index - first).days.to_numpy(dtype=float)
        slope = theilslopes(clear.to_numpy(), days)[0]
        after = daily.loc[last + pd.Timedelta(days=2) : last + pd.Timedelta(days=10)]
        after = after.loc[after["clear"].fillna(False).astype(bool), "ratio"].dropna()
        recovery = after.iloc[:3].median() - clear.iloc[-3:].median() if len(after) else np.nan
        rows.append(
            {
                "first": first,
                "last": last,
                "days": (last - first).days + 1,
                "clear_days": len(clear),
                "slope_pct_per_day": round(slope * 100, 4),
                "recovery_after_rain": round(float(recovery), 4)
                if not np.isnan(recovery)
                else np.nan,
            }
        )
    return pd.DataFrame(rows)


def estimate_rate(daily: pd.DataFrame, rain_mm: pd.Series, seed: int = 0) -> dict[str, Any]:
    """Soiling rate (% of output lost per day) with a bootstrap 90% interval."""
    periods = period_slopes(daily, rain_mm)
    if periods.empty:
        return {"rate_pct_per_day": np.nan, "ci90": [np.nan, np.nan], "periods": 0}
    rates = -periods["slope_pct_per_day"].to_numpy()
    rng = np.random.default_rng(seed)
    boot = [np.median(rng.choice(rates, len(rates))) for _ in range(2000)]
    return {
        "rate_pct_per_day": round(float(np.median(rates)), 4),
        "ci90": [round(float(np.percentile(boot, 5)), 4), round(float(np.percentile(boot, 95)), 4)],
        "periods": len(periods),
        "median_period_days": float(periods["days"].median()),
        "median_recovery_after_rain": round(float(periods["recovery_after_rain"].median()), 4),
    }


def inject_rain_soiling(
    pred: pd.DataFrame, site: Site, rain_mm: pd.Series, rate_pct_per_day: float
) -> pd.DataFrame:
    """Copy of `pred` with soiling that grows every day and is washed by rain (validation)."""
    cfg = load_monitoring_config()["soiling"]
    loss, losses = 0.0, {}
    for day, rain in rain_mm.fillna(0).items():
        loss = 0.0 if rain >= cfg["rain_reset_mm"] else min(loss + rate_pct_per_day / 100, 0.5)
        losses[day] = loss
    per_day = pd.Series(losses)
    dates = pd.DatetimeIndex(local_dates(pred.index, site))
    out = pred.copy()
    out["actual"] = out["actual"] * (1 - per_day.reindex(dates).fillna(0).to_numpy())
    return out
