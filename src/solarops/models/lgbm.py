"""LightGBM helpers shared by the performance and forecast models.

A saved model is two files: LightGBM's own text format (<name>.txt) and a JSON with
what serving needs to use it again (<name>.json: feature list, weather source, scale
of the physics baseline, training period...). Plain files, ready for DVC or MLflow.
"""

import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from solarops.config import load_model_config


def train(x: pd.DataFrame, y: pd.Series, base: pd.Series | None = None) -> lgb.Booster:
    """Train with the parameters of configs/models.yaml.

    With `base` (the calibrated physics prediction), the model learns y - base: the
    correction that physics misses. `predict` must then get the same base.
    """
    cfg = load_model_config()["lightgbm"]
    label = y if base is None else y - base
    data = lgb.Dataset(x, label=label, free_raw_data=True)
    return lgb.train(cfg["params"], data, num_boost_round=cfg["num_boost_round"])


def predict(booster: lgb.Booster, x: pd.DataFrame, base: pd.Series | None = None) -> pd.Series:
    """Predictions per kWp, never negative, NaN where all inputs are missing."""
    values = booster.predict(x[booster.feature_name()])
    if base is not None:
        values = values + base.to_numpy()
    out = pd.Series(np.clip(values, 0, None), index=x.index)
    return out.where(x.notna().any(axis=1))


def save(booster: lgb.Booster, folder: Path, name: str, info: dict[str, Any]) -> Path:
    """Write <name>.txt (model) and <name>.json (info). Returns the model path."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.txt"
    booster.save_model(str(path))
    info = {**info, "features": booster.feature_name()}
    (folder / f"{name}.json").write_text(json.dumps(info, indent=2, default=str))
    return path


def load(folder: Path, name: str) -> tuple[lgb.Booster, dict[str, Any]]:
    """Load a model saved by `save`."""
    booster = lgb.Booster(model_file=str(folder / f"{name}.txt"))
    info = json.loads((folder / f"{name}.json").read_text())
    return booster, info
