"""Clean the 15-minute production data: fix what is certain, flag what is suspicious.

Principle: values that are physically impossible are removed (set to NaN); values that
are possible but suspicious are kept and FLAGGED. Phase 4 needs real faults and
outages, so cleaning must not delete them. Training code filters with `is_valid`.

Rules, in order (thresholds in configs/settings.yaml, 'cleaning'):
  night     sun below the horizon: AC and POA set to 0 (removes negative or offset
            night readings), flagged so models can skip night rows
  negative  small negative daytime AC / POA (sensor offset) clipped to 0
  outlier   impossible values -> NaN: POA outside its range, AC above 1.2 x kWp,
            ambient temperature outside its range
  clipped   AC at the inverter limit while POA is high: real, but power no longer
            follows irradiance (flag only)
  stuck     the same non-zero value repeated for 2 h or more (frozen logger) -> NaN
  outage    a sunny day with almost no AC energy (whole day flagged, values kept)
  ratio     AC / POA far from normal for that time (fault, shading, snow; flag only)
  filled    gaps up to 1 h inside daylight interpolated in time (flagged)
"""

from typing import Any

import numpy as np
import pandas as pd
import pvlib

from solarops.config import Site, load_settings
from solarops.validation.schemas import FLAG_COLUMNS

STEP = pd.Timedelta("15min")


def solar_elevation(index: pd.DatetimeIndex, site: Site, label_offset: pd.Timedelta) -> pd.Series:
    """Apparent sun elevation at the middle of each bin (labels are bin ends)."""
    mid = index - label_offset
    position = pvlib.solarposition.get_solarposition(mid, site.latitude, site.longitude)
    return pd.Series(position["apparent_elevation"].to_numpy(), index=index)


def solar_date(index: pd.DatetimeIndex, site: Site) -> pd.Index:
    """Local solar day of each timestamp: a whole daylight period falls in one day."""
    return pd.Index((index - STEP / 2 + pd.Timedelta(hours=site.longitude / 15)).date)


def run_lengths(values: pd.Series) -> pd.Series:
    """Length of the run of identical consecutive values that each row belongs to."""
    run_id = (values != values.shift()).cumsum()
    return values.groupby(run_id).transform("size")


def clean(df: pd.DataFrame, site: Site) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply the cleaning rules to an interim 15-min table. Returns (table, report)."""
    cfg = load_settings()["cleaning"]
    out = df.copy()
    capacity_w = site.capacity_kwp * 1000
    flags = pd.DataFrame(False, index=out.index, columns=FLAG_COLUMNS)

    elevation = solar_elevation(out.index, site, STEP / 2)
    night = elevation < cfg["night_sun_elevation_deg"]
    day = ~night
    flags["flag_night"] = night
    missing_ac_before = out.loc[day, "ac_power_w"].isna().mean()

    # night: power and irradiance are zero by physics
    out.loc[night, ["ac_power_w", "poa_wm2"]] = 0.0

    # negative daytime offsets
    out[["ac_power_w", "poa_wm2"]] = out[["ac_power_w", "poa_wm2"]].clip(lower=0)

    # impossible values -> NaN
    poa_low, poa_high = cfg["poa_range_wm2"]
    bad_poa = (out["poa_wm2"] < max(poa_low, 0)) | (out["poa_wm2"] > poa_high)
    bad_ac = out["ac_power_w"] > cfg["max_ac_over_capacity"] * capacity_w
    t_low, t_high = cfg["ambient_temp_range_c"]
    bad_temp = (out["ambient_temp_c"] < t_low) | (out["ambient_temp_c"] > t_high)
    out.loc[bad_poa, "poa_wm2"] = np.nan
    out.loc[bad_ac, "ac_power_w"] = np.nan
    out.loc[bad_temp, "ambient_temp_c"] = np.nan
    flags["flag_outlier"] = bad_poa | bad_ac

    # clipping at the inverter limit
    ac_day = out.loc[day, "ac_power_w"].dropna()
    ac_limit = ac_day.quantile(0.999) if len(ac_day) else np.inf
    clipped = (
        day
        & (out["ac_power_w"] >= cfg["clipping_share_of_max"] * ac_limit)
        & (out["poa_wm2"] >= cfg["clipping_min_poa_wm2"])
    )
    flags["flag_clipped"] = clipped

    # frozen values (not clipping: a clipped inverter legitimately repeats its limit)
    stuck = pd.Series(False, index=out.index)
    for column in ["ac_power_w", "poa_wm2"]:
        series = out[column]
        frozen = (run_lengths(series) >= cfg["stuck_min_steps"]) & (series > 0) & day & ~clipped
        out.loc[frozen, column] = np.nan
        stuck |= frozen
    flags["flag_stuck"] = stuck

    # outage days: plenty of sun, almost no energy
    days = solar_date(out.index, site)
    hours = STEP.total_seconds() / 3600
    insolation = (out["poa_wm2"].fillna(0) * hours / 1000).groupby(days).transform("sum")
    energy = (out["ac_power_w"].fillna(0) * hours / 1000).groupby(days).transform("sum")
    expected = insolation * site.capacity_kwp
    outage_day = (insolation >= cfg["outage_min_poa_insolation_kwh_m2"]) & (
        energy < 0.02 * expected
    )
    flags["flag_outage"] = outage_day & day

    # AC/POA ratio far from normal (when there is real sunlight)
    sunny = out["poa_wm2"] >= cfg["ratio_outlier_min_poa_wm2"]
    ratio = (out["ac_power_w"] / capacity_w) / (out["poa_wm2"] / 1000)
    odd = (ratio < cfg["ratio_outlier_low"]) | (ratio > cfg["ratio_outlier_high"])
    flags["flag_ratio"] = sunny & odd & ~flags["flag_outage"]

    # fill short daytime gaps (only gaps that are short as a whole)
    limit = int(pd.Timedelta(cfg["max_gap_fill"]) / STEP)
    filled_any = pd.Series(False, index=out.index)
    for column in ["ac_power_w", "poa_wm2", "module_temp_c", "ambient_temp_c"]:
        missing = out[column].isna()
        short_gap = missing & (run_lengths(missing) <= limit)
        interpolated = out[column].interpolate(method="time", limit_area="inside")
        out[column] = out[column].where(~short_gap, interpolated)
        filled_any |= short_gap & out[column].notna() & day
    flags["flag_filled"] = filled_any

    bad = flags[["flag_outlier", "flag_stuck", "flag_ratio", "flag_outage"]].any(axis=1)
    out["is_valid"] = day & out["ac_power_w"].notna() & out["poa_wm2"].notna() & ~bad
    out = pd.concat([out, flags], axis=1)

    n_day = int(day.sum())
    report: dict[str, Any] = {
        "site": site.id,
        "rows": len(out),
        "daytime_rows": n_day,
        "missing_ac_daytime_before": round(float(missing_ac_before), 4),
        "missing_ac_daytime_after": round(float(out.loc[day, "ac_power_w"].isna().mean()), 4),
        "inverter_limit_w": None if np.isinf(ac_limit) else round(float(ac_limit), 1),
        "flags_share_of_daytime": {
            f: round(float(flags.loc[day, f].mean()), 4) for f in FLAG_COLUMNS if f != "flag_night"
        },
        "valid_share_of_daytime": round(float(out.loc[day, "is_valid"].mean()), 4),
        "outage_days": int(
            pd.Series(outage_day.to_numpy(), index=days).groupby(level=0).any().sum()
        ),
    }
    return out, report
