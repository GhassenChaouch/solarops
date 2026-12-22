"""Pydantic schemas: what the API accepts and returns.

Times are ISO 8601 in UTC. Power is in kW (for the whole system) and also per kWp
where comparing sites matters.
"""

from typing import Literal

from pydantic import BaseModel, Field


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    models: list[str]
    processed_sites: list[str]
    monitoring_outputs: dict[str, bool]


class SiteOut(BaseModel):
    id: str
    name: str
    kind: Literal["pvdaq", "dataprize", "simulated"]
    latitude: float
    longitude: float
    timezone: str
    capacity_kwp: float
    tilt_deg: float
    azimuth_deg: float
    has_measured_data: bool = Field(description="real production data (not simulated)")
    has_performance_model: bool
    data_start: str | None = None
    data_end: str | None = None
