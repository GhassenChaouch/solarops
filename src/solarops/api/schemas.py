"""Pydantic schemas: what the API accepts and returns.

Times are ISO 8601 in UTC. Power is in kW (for the whole system) and also per kWp
where comparing sites matters.
"""

from datetime import date as date_
from datetime import datetime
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


FeatureSetName = Literal["weather", "weather_sensors"]
AlertKind = Literal[
    "dead_inverter", "partial_loss", "soiling", "shading", "snow", "over_performance"
]


class ExpectedHour(BaseModel):
    time: datetime = Field(description="end of the hour, UTC")
    actual_kw: float | None
    expected_kw: float
    physics_kw: float = Field(description="calibrated pvlib model alone, for comparison")
    ratio: float | None = Field(description="actual / expected, only when the sun is high enough")
    is_valid: bool = Field(description="passed the Phase 2 quality checks")


class ExpectedDay(BaseModel):
    date: date_ = Field(description="local date of the site")
    actual_kwh: float
    expected_kwh: float
    ratio: float
    hours_used: int


class Expected(BaseModel):
    site_id: str
    feature_set: FeatureSetName
    in_sample: bool = Field(
        description="the range overlaps the model's training period: the expectation is "
        "optimistic there (the alerts use out-of-fold predictions instead)"
    )
    hourly: list[ExpectedHour]
    daily: list[ExpectedDay]


class Alert(BaseModel):
    site_id: str
    kind: AlertKind
    start: date_
    detected: date_
    end: date_ | None = Field(description="first day back to normal (exclusive)")
    open: bool
    mean_ratio: float = Field(description="actual / expected during the alert")
    lost_kwh_per_kwp: float = Field(description="negative for over-performance")
