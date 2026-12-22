"""Load the YAML configuration: site registry (configs/sites.yaml) and settings.

Everything else in the package gets paths, thresholds and site parameters from here,
so there are no hard-coded values spread over the modules.
"""

import os
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"

SiteKind = Literal["pvdaq", "dataprize", "simulated"]


@dataclass(frozen=True)
class Site:
    """One PV system. Angles in degrees; azimuth 180 = facing south."""

    id: str
    name: str
    kind: SiteKind
    latitude: float
    longitude: float
    timezone: str
    capacity_kwp: float
    tilt_deg: float
    azimuth_deg: float
    elevation_m: float = 0.0
    system_id: int | None = None
    local_time_dst: bool = True
    utc_from_local: bool = False  # ignore the source's UTC column, rebuild from local time
    data_start: str | None = None  # "YYYY-MM"
    data_end: str | None = None
    interval_min: int | None = None
    metrics: dict[str, Any] = field(default_factory=dict)  # PVDAQ metric ids
    files: dict[str, list[str]] = field(default_factory=dict)  # Data Prize CSV files
    columns: dict[str, str] = field(default_factory=dict)  # Data Prize CSV columns

    @property
    def local_clock(self) -> str:
        """Time zone that the site's local timestamps are written in.

        With DST this is the IANA zone. Without DST it is the zone's standard offset all
        year, e.g. Denver -> 'Etc/GMT+7' (UTC-7; the sign in Etc/ names is reversed).
        """
        if self.local_time_dst:
            return self.timezone
        january = datetime(2019, 1, 15, tzinfo=ZoneInfo(self.timezone))
        offset = january.utcoffset()
        assert offset is not None
        hours = int(offset.total_seconds() // 3600)
        return f"Etc/GMT{-hours:+d}"


def _site_from_dict(raw: dict[str, Any], kind: SiteKind) -> Site:
    def as_month(value: Any) -> str | None:
        # YAML reads 2015-11 as text, but be safe if it ever becomes a date.
        return None if value is None else str(value)[:7]

    return Site(
        id=raw["id"],
        name=raw["name"],
        kind=kind,
        latitude=float(raw["latitude"]),
        longitude=float(raw["longitude"]),
        timezone=raw["timezone"],
        capacity_kwp=float(raw["capacity_kwp"]),
        tilt_deg=float(raw["tilt_deg"]),
        azimuth_deg=float(raw["azimuth_deg"]),
        elevation_m=float(raw.get("elevation_m", 0.0)),
        system_id=raw.get("system_id"),
        local_time_dst=bool(raw.get("local_time_dst", True)),
        utc_from_local=bool(raw.get("utc_from_local", False)),
        data_start=as_month(raw.get("data_start")),
        data_end=as_month(raw.get("data_end")),
        interval_min=raw.get("interval_min"),
        metrics=raw.get("metrics", {}),
        files=raw.get("files", {}),
        columns=raw.get("columns", {}),
    )


@lru_cache
def load_sites(path: Path = CONFIG_DIR / "sites.yaml") -> dict[str, Site]:
    """All sites from sites.yaml, keyed by site id (e.g. 'pvdaq_1423', 'tunis')."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    sections: list[tuple[str, SiteKind]] = [
        ("pvdaq_systems", "pvdaq"),
        ("dataprize_systems", "dataprize"),
        ("simulated_sites", "simulated"),
    ]
    sites: dict[str, Site] = {}
    for section, kind in sections:
        for entry in raw.get(section) or []:
            site = _site_from_dict(entry, kind)
            sites[site.id] = site
    return sites


def get_site(site_id: str) -> Site:
    sites = load_sites()
    if site_id not in sites:
        raise KeyError(f"Unknown site '{site_id}'. Known: {sorted(sites)}")
    return sites[site_id]


@lru_cache
def load_settings(path: Path = CONFIG_DIR / "settings.yaml") -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def data_path(kind: Literal["data", "raw", "interim", "processed", "cache"]) -> Path:
    """Absolute data folder. SOLAROPS_DATA_DIR moves the whole data tree."""
    relative = Path(load_settings()["paths"][kind])
    root = os.environ.get("SOLAROPS_DATA_DIR")
    if root:
        relative = Path(root) / relative.relative_to("data")
    return relative if relative.is_absolute() else REPO_ROOT / relative


def load_model_config(path: Path = CONFIG_DIR / "models.yaml") -> dict[str, Any]:
    """Model settings (configs/models.yaml)."""
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def models_dir() -> Path:
    """Folder for trained model files and metrics (configs/models.yaml 'output_dir')."""
    relative = Path(load_model_config()["output_dir"])
    return relative if relative.is_absolute() else REPO_ROOT / relative
