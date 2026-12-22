"""Feature pipeline: one module, used for training AND serving.

Input: an hourly table with a UTC index labelled by hour end (like data/processed/), and
the name of the weather source to read:

    "observed"  archive weather (ERA5)               -> performance model
    "hfc"       historical forecasts (hfc_* columns) -> forecast model, short leads
    "d1", "d2"  forecasts issued ~1 / ~2 days before -> forecast model, day-ahead

Every source is renamed to the same plain names first, so the rest of the pipeline (and
the model) never knows where the weather came from. At serving time, a live forecast
renamed the same way goes through exactly the same code.

Features:
    weather       ghi, dni, dhi, gti (tilted, from Open-Meteo), air temp, cloud, wind
    sun           elevation, cos(azimuth), sin(azimuth), cos(angle of incidence)
    clear sky     clear-sky GHI and clear-sky index (how cloudy, 0 = overcast, 1 = clear)
    physics       pvlib plane-of-array irradiance, cell temperature, and the physics
                  model's power per kWp (a very strong single feature)
    calendar      hour of day and day of year as sin/cos pairs (23h is close to 0h)

Power lags (forecast model only) are added by `add_power_lags`, and always respect
the horizon: a forecast made h hours ahead can only use power that is h hours old.
"""

from typing import Literal

import numpy as np
import pandas as pd
import pvlib

from solarops.config import Site
from solarops.ingestion.simulate import simulate_power, solar_position_mid_hour

Source = Literal["observed", "hfc", "d1", "d2"]

WEATHER_COLUMNS = [
    "ghi_wm2",
    "dni_wm2",
    "dhi_wm2",
    "gti_wm2",
    "temp_air_c",
    "cloud_cover_pct",
    "wind_speed_ms",
]

FEATURE_COLUMNS = [
    *WEATHER_COLUMNS,
    "sun_elevation_deg",
    "sun_azimuth_cos",
    "sun_azimuth_sin",
    "aoi_cos",
    "clearsky_ghi_wm2",
    "clearsky_index",
    "poa_model_wm2",
    "cell_temp_model_c",
    "physics_kw_per_kwp",
    "hour_sin",
    "hour_cos",
    "doy_sin",
    "doy_cos",
]

SENSOR_COLUMNS = ["poa_wm2", "module_temp_c"]  # measured on site, when a site has them


def weather_from(df: pd.DataFrame, source: Source) -> pd.DataFrame:
    """The weather of one source, renamed to the plain column names."""
    if source == "observed":
        names = {c: c for c in WEATHER_COLUMNS}
    elif source == "hfc":
        names = {f"hfc_{c}": c for c in WEATHER_COLUMNS}
    else:
        names = {f"{c}_{source}": c for c in WEATHER_COLUMNS}
    missing = [c for c in names if c not in df.columns]
    if missing:
        raise KeyError(f"weather source '{source}' needs columns {missing}")
    return df[list(names)].rename(columns=names)


def clearsky_ghi(index: pd.DatetimeIndex, site: Site) -> pd.Series:
    """Clear-sky GHI (Ineichen model, climatological turbidity) at the middle of each hour."""
    location = pvlib.location.Location(site.latitude, site.longitude, altitude=site.elevation_m)
    clear = location.get_clearsky(index - pd.Timedelta(minutes=30), model="ineichen")
    return pd.Series(clear["ghi"].to_numpy(), index=index)


def calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Hour of day and day of year on circles, so that the end of a cycle meets its start."""
    hour = (index - pd.Timedelta(minutes=30)).hour + 0.5  # middle of the hour
    doy = index.day_of_year
    return pd.DataFrame(
        {
            "hour_sin": np.sin(2 * np.pi * hour / 24),
            "hour_cos": np.cos(2 * np.pi * hour / 24),
            "doy_sin": np.sin(2 * np.pi * doy / 365.25),
            "doy_cos": np.cos(2 * np.pi * doy / 365.25),
        },
        index=index,
    )


def build_features(df: pd.DataFrame, site: Site, source: Source) -> pd.DataFrame:
    """Model inputs for every hour of `df`, from the weather of `source`.

    Pure function of the weather and the site: no power column is read, so it can't leak
    the target. Columns: FEATURE_COLUMNS.
    """
    weather = weather_from(df, source).astype("float64")
    index = weather.index
    sun = solar_position_mid_hour(index, site)
    aoi = pvlib.irradiance.aoi(
        site.tilt_deg, site.azimuth_deg, sun["apparent_zenith"], sun["azimuth"]
    )
    clear = clearsky_ghi(index, site)
    physics = simulate_power(weather.fillna({"wind_speed_ms": 1.0}), site)

    out = weather.copy()
    out["sun_elevation_deg"] = sun["apparent_elevation"]
    out["sun_azimuth_cos"] = np.cos(np.radians(sun["azimuth"]))
    out["sun_azimuth_sin"] = np.sin(np.radians(sun["azimuth"]))
    out["aoi_cos"] = np.cos(np.radians(aoi)).clip(lower=0)
    out["clearsky_ghi_wm2"] = clear
    # below ~20 W/m2 of clear sky the ratio is noise (dawn, dusk)
    out["clearsky_index"] = (weather["ghi_wm2"] / clear).where(clear > 20, 0.0).clip(0, 1.5)
    out["poa_model_wm2"] = physics["poa_wm2"]
    out["cell_temp_model_c"] = physics["cell_temp_c"]
    out["physics_kw_per_kwp"] = physics["ac_power_w"] / (site.capacity_kwp * 1000)
    out = out.join(calendar_features(index))
    return out[FEATURE_COLUMNS]


def target_kw_per_kwp(df: pd.DataFrame, site: Site) -> pd.Series:
    """The target: AC power per kWp installed, so all sites share one scale (0 to ~1)."""
    return df["ac_power_w"] / (site.capacity_kwp * 1000)


def add_power_lags(
    features: pd.DataFrame, power_kw_per_kwp: pd.Series, horizon_h: int
) -> pd.DataFrame:
    """Add past-power features that were KNOWN when a forecast `horizon_h` ahead was made.

    For a target hour t, the forecast is issued at t - h. So:
      power_same_hour_lag   power at the same hour on the most recent day before t - h
                            (h <= 24: yesterday; 24 < h <= 48: two days ago)
      power_mean_24h_lag    mean power over the 24 hours ending at t - h
      horizon_h             the horizon itself, so one model can serve all horizons
    """
    if horizon_h < 1:
        raise ValueError("horizon must be at least 1 hour")
    days_back = -(-horizon_h // 24)  # ceil(h / 24)
    power = power_kw_per_kwp.reindex(features.index)
    out = features.copy()
    out["power_same_hour_lag"] = power.shift(24 * days_back, freq="h").reindex(features.index)
    rolling = power.rolling("24h", min_periods=12).mean()
    out["power_mean_24h_lag"] = rolling.shift(horizon_h, freq="h").reindex(features.index)
    out["horizon_h"] = float(horizon_h)
    return out


LAG_COLUMNS = ["power_same_hour_lag", "power_mean_24h_lag", "horizon_h"]
