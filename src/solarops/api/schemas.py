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


CleaningAction = Literal["clean_now", "wait_for_rain", "not_yet"]


class ForecastHour(BaseModel):
    time: datetime = Field(description="end of the hour, UTC")
    horizon_h: int = Field(description="hours after the issue time")
    kw: float
    physics_kw: float = Field(description="calibrated pvlib model alone")
    ghi_wm2: float
    cloud_cover_pct: float
    temp_air_c: float
    precip_mm: float


class EnergyDay(BaseModel):
    date: date_ = Field(description="local date")
    kwh: float


class Forecast(BaseModel):
    site_id: str
    issued_at: datetime
    method: Literal["model", "physics"]
    model: str | None
    capacity_kwp: float
    timezone: str
    hourly: list[ForecastHour]
    daily: list[EnergyDay]


class RainDay(BaseModel):
    date: date_
    mm: float


class CleaningAdvice(BaseModel):
    site_id: str
    date: date_
    action: CleaningAction
    reason: str
    soiling_loss_pct: float = Field(description="estimated from dry days since the last wash")
    clean_at_loss_pct: float | None = Field(
        description="loss at which a visit pays (L*); None: never pays at current output"
    )
    worth_it_from: date_ | None = None
    visit_cost_tnd: float
    tariff_tnd_per_kwh: float
    soiling_rate_pct_per_day: float = Field(description="assumed unless measured")
    recent_daily_kwh: float
    last_washing_rain: date_ | None
    rain_next_days: list[RainDay]
    backtest: list[dict[str, float | str]] | None = Field(
        None, description="strategies compared on 2017-2025 weather (Tunisian sites)"
    )
