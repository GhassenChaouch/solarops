"""Where the API finds its inputs: model files, processed data, Phase 4 outputs.

The API never trains anything. It reads what the pipelines wrote:
  models/                         <site>_<model>.txt + .json   (Phase 3, models.lgbm.save)
  data/processed/<site>.parquet   hourly data with weather     (Phase 2)
  data/processed/monitoring/      alerts, cleaning backtest... (Phase 4, monitoring.run)
  data/live/                      replay clock and alert log   (Phase 8, pipelines.replay)

One Store is created at startup and shared by all requests; files are loaded on first use
and kept in memory. Tests give the app a Store that points at small temporary folders.
When the owner adds a model registry (MLflow) only this class has to change.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import lightgbm as lgb
import pandas as pd

from solarops.config import data_path, models_dir
from solarops.models import lgbm
from solarops.pipelines.replay import ReplayPaths


@dataclass
class Store:
    models: Path
    processed: Path
    monitoring: Path
    live: Path | None = None  # the replay's folder; None: no live monitoring
    _models: dict[str, tuple[lgb.Booster, dict[str, Any]]] = field(default_factory=dict)
    _frames: dict[str, pd.DataFrame] = field(default_factory=dict)

    @classmethod
    def default(cls) -> "Store":
        processed = data_path("processed")
        return cls(
            models=models_dir(),
            processed=processed,
            monitoring=processed / "monitoring",
            live=ReplayPaths.from_config().live,
        )

    # models -----------------------------------------------------------------------------
    def model_names(self) -> list[str]:
        return sorted(p.stem for p in self.models.glob("*.txt"))

    def has_model(self, name: str) -> bool:
        return (self.models / f"{name}.txt").exists()

    def model(self, name: str) -> tuple[lgb.Booster, dict[str, Any]]:
        """(booster, info) of a saved model; FileNotFoundError if it doesn't exist."""
        if name not in self._models:
            if not self.has_model(name):
                raise FileNotFoundError(f"model '{name}' not found in {self.models}")
            self._models[name] = lgbm.load(self.models, name)
        return self._models[name]

    # data -------------------------------------------------------------------------------
    def processed_sites(self) -> list[str]:
        return sorted(p.stem for p in self.processed.glob("*.parquet"))

    def processed_site(self, site_id: str) -> pd.DataFrame:
        """Hourly processed table of a site (Phase 2), UTC index."""
        if site_id not in self._frames:
            path = self.processed / f"{site_id}.parquet"
            if not path.exists():
                raise FileNotFoundError(f"no processed data for '{site_id}'")
            self._frames[site_id] = pd.read_parquet(path)
        return self._frames[site_id]

    def monitoring_file(self, name: str) -> Path:
        return self.monitoring / name

    def monitoring_csv(self, name: str, **kwargs: Any) -> pd.DataFrame:
        """A Phase 4 CSV, read on each call (small files, and the monitoring run may
        rewrite them while the API is up)."""
        path = self.monitoring_file(name)
        if not path.exists():
            raise FileNotFoundError(f"{name} not found: run scripts/run_monitoring.py")
        return pd.read_csv(path, **kwargs)

    # live (replay) ----------------------------------------------------------------------
    def replay_paths(self) -> ReplayPaths:
        """Where the replay simulator writes; LookupError if no replay was started."""
        if self.live is None or not (self.live / "state.json").exists():
            raise LookupError("no live monitoring: start one with scripts/run_replay.py start")
        return ReplayPaths(self.live, self.live / "models")
