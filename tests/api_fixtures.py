"""A small Store for the API tests: synthetic data, real (tiny) models, no network."""

from pathlib import Path

import pandas as pd

from solarops.api.store import Store
from solarops.config import get_site
from solarops.models import lgbm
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
    return store
