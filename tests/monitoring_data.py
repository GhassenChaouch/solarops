"""Synthetic expected/actual series for the monitoring tests (no network, no files)."""

import numpy as np
import pandas as pd

from solarops.config import get_site

SITE = get_site("tunis")  # Africa/Tunis, UTC+1


def healthy(days: int = 200, noise: float = 0.02, seed: int = 0) -> pd.DataFrame:
    """Hourly daytime predictions like models/*_oof.parquet: actual ~ expected * (1 + noise).

    Local daytime 7:00-18:00 (UTC 6:00-17:00 bins), a bell-shaped expected curve.
    """
    rng = np.random.default_rng(seed)
    index = pd.date_range("2024-01-01", periods=days * 24, freq="h", tz="UTC", name="time")
    local_hour = (index - pd.Timedelta(minutes=30)).tz_convert(SITE.timezone).hour
    day = (local_hour >= 7) & (local_hour <= 18)
    index = index[day]
    local_hour = local_hour[day]
    expected = 0.8 * np.sin(np.pi * (local_hour - 6.5) / 12.5)
    daily_noise = np.repeat(rng.normal(0, noise, days), day.reshape(days, 24).sum(axis=1))
    actual = expected * (1 + daily_noise + rng.normal(0, noise / 2, len(index)))
    return pd.DataFrame(
        {
            "actual": actual,
            "expected": expected,
            "physics": expected,
            "clearsky": expected,
            "is_valid": True,
        },
        index=index,
    )
