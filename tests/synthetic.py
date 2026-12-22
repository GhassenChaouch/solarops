"""Synthetic processed-like site data shared by the model tests (no network)."""

import numpy as np
import pandas as pd

from solarops.config import get_site
from solarops.validation.schemas import FLAG_COLUMNS

SITE = get_site("tunis")


def synthetic_site(years: int = 2) -> pd.DataFrame:
    """Processed-like table where power is a known function of irradiance."""
    rng = np.random.default_rng(0)
    index = pd.date_range("2022-01-01 01:00", periods=24 * 365 * years, freq="h", tz="UTC")
    index.name = "time"
    hour = (index - pd.Timedelta(minutes=30)).hour + 0.5
    season = 0.75 + 0.25 * np.cos(2 * np.pi * (index.day_of_year - 172) / 365)
    clouds = rng.uniform(0.3, 1.0, len(index))
    bell = np.clip(np.cos((hour - 11.5) / 12 * np.pi), 0, None) * season * clouds
    df = pd.DataFrame(
        {
            "ghi_wm2": 1000 * bell,
            "dni_wm2": 850 * bell,
            "dhi_wm2": 120 * bell,
            "gti_wm2": 1050 * bell,
            "temp_air_c": 20 + 10 * bell,
            "cloud_cover_pct": 100 * (1 - clouds),
            "wind_speed_ms": 3.0,
            "poa_wm2": 1050 * bell,
            "module_temp_c": 25 + 25 * bell,
        },
        index=index,
    )
    df["ac_power_w"] = SITE.capacity_kwp * 1000 * 0.8 * bell
    for flag in FLAG_COLUMNS:
        df[flag] = False
    df["flag_night"] = bell == 0
    df["is_valid"] = ~df["flag_night"]
    return df
