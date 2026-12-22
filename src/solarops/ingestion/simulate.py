"""Simulated PV production with pvlib, for sites that have no measured data.

The Tunisian sites (Tunis, Sfax, Tozeur, Gabès, Bizerte) have weather from Open-Meteo
but no production meter. This module turns hourly weather into the AC power that a
typical fixed PV system would produce there (a PVWatts-style model):

    sun position -> plane-of-array irradiance (Perez transposition)
                 -> incidence-angle losses on the direct beam
                 -> cell temperature (SAPM model, from irradiance, air temp and wind)
                 -> DC power (nameplate x irradiance/1000, minus temperature losses)
                 -> system losses (soiling, wiring, mismatch... ~14%)
                 -> AC power (inverter efficiency, clipped at the inverter rating)

All parameters are in configs/settings.yaml ('simulation'); the site's capacity, tilt
and azimuth come from sites.yaml.
"""

from datetime import date

import pandas as pd
import pvlib

from solarops.config import Site, load_settings
from solarops.ingestion.openmeteo import fetch_archive


def solar_position_mid_hour(index: pd.DatetimeIndex, site: Site) -> pd.DataFrame:
    """Sun position at the middle of each hour.

    Open-Meteo hourly radiation is the mean of the PRECEDING hour (label = hour end), so
    the representative sun position is 30 minutes before the label.
    """
    mid = index - pd.Timedelta(minutes=30)
    position = pvlib.solarposition.get_solarposition(
        mid, site.latitude, site.longitude, altitude=site.elevation_m
    )
    position.index = index
    return position


def simulate_power(weather: pd.DataFrame, site: Site) -> pd.DataFrame:
    """Hourly AC power from weather (columns ghi_wm2, dni_wm2, dhi_wm2, temp_air_c,
    wind_speed_ms; UTC index labelled by hour end). Pure function: no I/O."""
    cfg = load_settings()["simulation"]
    sun = solar_position_mid_hour(weather.index, site)
    dni_extra = pvlib.irradiance.get_extra_radiation(weather.index)
    airmass = pvlib.atmosphere.get_relative_airmass(sun["apparent_zenith"])
    poa = pvlib.irradiance.get_total_irradiance(
        surface_tilt=site.tilt_deg,
        surface_azimuth=site.azimuth_deg,
        solar_zenith=sun["apparent_zenith"],
        solar_azimuth=sun["azimuth"],
        dni=weather["dni_wm2"],
        ghi=weather["ghi_wm2"],
        dhi=weather["dhi_wm2"],
        dni_extra=dni_extra,
        airmass=airmass,
        albedo=cfg["albedo"],
        model=cfg["transposition"],
    ).fillna(0.0)
    aoi = pvlib.irradiance.aoi(
        site.tilt_deg, site.azimuth_deg, sun["apparent_zenith"], sun["azimuth"]
    )
    iam = pvlib.iam.physical(aoi)  # reflection losses grow at grazing angles
    poa_effective = poa["poa_direct"] * iam + poa["poa_diffuse"]

    params = pvlib.temperature.TEMPERATURE_MODEL_PARAMETERS["sapm"][cfg["temperature_model"]]
    cell_temp = pvlib.temperature.sapm_cell(
        poa["poa_global"], weather["temp_air_c"], weather["wind_speed_ms"], **params
    )
    pdc0 = site.capacity_kwp * 1000
    dc = pvlib.pvsystem.pvwatts_dc(poa_effective, cell_temp, pdc0, cfg["gamma_pdc"])
    dc = dc * (1 - cfg["system_losses_pct"] / 100)
    ac = pvlib.inverter.pvwatts(
        dc,
        pdc0=pdc0 / cfg["dc_ac_ratio"] / cfg["inverter_efficiency"],
        eta_inv_nom=cfg["inverter_efficiency"],
    )
    return pd.DataFrame(
        {
            "ac_power_w": ac.clip(lower=0).fillna(0.0),
            "poa_wm2": poa["poa_global"],
            "cell_temp_c": cell_temp,
            "solar_elevation_deg": sun["apparent_elevation"],
        },
        index=weather.index,
    )


def simulate_site(site: Site, start: date | None = None, end: date | None = None) -> pd.DataFrame:
    """Fetch archive weather for the site and simulate its hourly production."""
    cfg = load_settings()["simulation"]
    start = start or date.fromisoformat(cfg["start"])
    end = end or date.fromisoformat(cfg["end"])
    weather = fetch_archive(site, start, end)
    return simulate_power(weather, site)
