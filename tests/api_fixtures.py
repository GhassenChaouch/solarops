"""A small Store for the API tests: synthetic data, real (tiny) models, no network."""

from pathlib import Path

import numpy as np
import pandas as pd

from solarops.api.store import Store
from solarops.config import Site, get_site
from solarops.features.build import build_features, target_kw_per_kwp
from solarops.models import lgbm
from solarops.models.baseline import fit_scale, physics_baseline
from solarops.models.performance import train_final
from synthetic import synthetic_site

MEASURED = get_site("pvdaq_1423")  # a registered measured site, fed synthetic data


def measured_frame() -> pd.DataFrame:
    df = synthetic_site(years=1)
    df["ac_power_w"] *= MEASURED.capacity_kwp / 10  # synthetic_site is built for 10 kWp
    return df


ALERTS = pd.DataFrame(
    {
        "site": ["pvdaq_1423", "pvdaq_1423", "pvdaq_4"],
        "kind": ["partial_loss", "over_performance", "snow"],
        "start": ["2022-03-01", "2022-06-10", "2021-01-05"],
        "detected": ["2022-03-02", "2022-06-12", "2021-01-06"],
        "end": ["2022-03-20", None, "2021-01-09"],
        "mean_ratio": [0.7, 1.2, 0.1],
        "lost_kwh_per_kwp": [12.5, -3.0, 4.0],
    }
)


def build_store(root: Path) -> Store:
    store = Store(models=root / "models", processed=root / "processed", monitoring=root / "mon")
    for folder in (store.models, store.processed, store.monitoring):
        folder.mkdir(parents=True)
    df = measured_frame()
    df.to_parquet(store.processed / f"{MEASURED.id}.parquet")
    for feature_set in ("weather", "weather_sensors"):
        booster, info = train_final(df, MEASURED, feature_set)
        lgbm.save(booster, store.models, f"{MEASURED.id}_performance_{feature_set}", info)
    ALERTS.to_csv(store.monitoring / "alerts.csv", index=False)
    save_tiny_forecast_model(store, df)
    return store


def save_tiny_forecast_model(store: Store, df: pd.DataFrame) -> None:
    """A no-lag forecast model with the served name: weather features + horizon_h."""
    x = build_features(df, MEASURED, "observed")
    x["horizon_h"] = np.resize(np.arange(1, 49, dtype=float), len(x))
    y = target_kw_per_kwp(df, MEASURED)
    scale = fit_scale(x["physics_kw_per_kwp"], y)
    booster = lgbm.train(x, y, physics_baseline(x, scale))
    info = {"model": "forecast", "uses_power_lags": False, "physics_scale": scale}
    lgbm.save(booster, store.models, "dataprize_2107_forecast_nolag", info)


def fake_live_weather(rain_on: dict[int, float] | None = None):
    """A stand-in for openmeteo.fetch_live: synthetic sunny weather around 'now'
    (2024-06-15 12:00 UTC), with rain (mm per day) on the given day offsets."""
    rain_on = rain_on or {}
    now = pd.Timestamp("2024-06-15 12:00", tz="UTC")

    def fetch(site: Site, past_days: int, forecast_days: int) -> pd.DataFrame:
        start = now.normalize() - pd.Timedelta(days=past_days)
        index = pd.date_range(
            start + pd.Timedelta(hours=1), periods=24 * (past_days + forecast_days), freq="h"
        )
        hour = (index - pd.Timedelta(minutes=30)).hour + 0.5
        bell = np.clip(np.cos((hour - 11.5) / 12 * np.pi), 0, None)
        df = pd.DataFrame(
            {
                "ghi_wm2": 1050 * bell,
                "dni_wm2": 950 * bell,
                "dhi_wm2": 110 * bell,
                "gti_wm2": 1100 * bell,
                "temp_air_c": 25 + 8 * bell,
                "cloud_cover_pct": 0.0,
                "wind_speed_ms": 3.0,
                "precip_mm": 0.0,
            },
            index=pd.DatetimeIndex(index, name="time"),
        )
        days = (index.normalize() - now.normalize()).days
        for offset, mm in rain_on.items():
            noon = (days == offset) & (hour == 12.5)
            df.loc[noon, "precip_mm"] = mm
        return df

    return fetch, now
