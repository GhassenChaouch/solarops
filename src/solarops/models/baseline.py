"""Baselines: simple models that the ML models must beat. All predict power per kWp.

physics      pvlib physics model on the given weather, times one scale factor fitted on
             the training period (it absorbs the site's real losses and capacity errors)
clear sky    the same physics model on a cloudless sky: what you'd predict knowing
             only the sun's position. Also scaled.
persistence  "same as before": the power at the same hour on the most recent day known
             when the forecast is issued. Forecast model only.

A model that can't beat the calibrated physics model has learned nothing useful.
"""

import pandas as pd
import pvlib

from solarops.config import Site
from solarops.ingestion.simulate import simulate_power


def fit_scale(physics: pd.Series, target: pd.Series) -> float:
    """One factor so that the physics model has no bias over the training hours."""
    both = pd.concat([physics, target], axis=1).dropna()
    total = both.iloc[:, 0].sum()
    return float(both.iloc[:, 1].sum() / total) if total > 0 else 1.0


def physics_baseline(features: pd.DataFrame, scale: float = 1.0) -> pd.Series:
    """pvlib physics power from the features' weather, scaled."""
    return (features["physics_kw_per_kwp"] * scale).rename("physics")


def clearsky_kw_per_kwp(index: pd.DatetimeIndex, site: Site) -> pd.Series:
    """Physics power per kWp under a clear sky (Ineichen), mild 20 degC and 1 m/s wind."""
    location = pvlib.location.Location(site.latitude, site.longitude, altitude=site.elevation_m)
    clear = location.get_clearsky(index - pd.Timedelta(minutes=30), model="ineichen")
    weather = pd.DataFrame(
        {
            "ghi_wm2": clear["ghi"].to_numpy(),
            "dni_wm2": clear["dni"].to_numpy(),
            "dhi_wm2": clear["dhi"].to_numpy(),
            "temp_air_c": 20.0,
            "wind_speed_ms": 1.0,
        },
        index=index,
    )
    power = simulate_power(weather, site)["ac_power_w"] / (site.capacity_kwp * 1000)
    return power.rename("clearsky")


def persistence_baseline(features_with_lags: pd.DataFrame) -> pd.Series:
    """Same hour on the latest day known at issue time (column from add_power_lags)."""
    return features_with_lags["power_same_hour_lag"].rename("persistence")
