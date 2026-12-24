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
    lost_kwh: float | None = Field(None, description="whole system, kWh")
    lost_tnd: float | None = Field(
        None, description="value of the lost energy at the STEG tariff (configs/monitoring.yaml)"
    )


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


class EstimateRequest(BaseModel):
    site_id: str | None = Field(None, description="a registered site, or give lat/lon")
    latitude: float | None = Field(None, ge=-90, le=90)
    longitude: float | None = Field(None, ge=-180, le=180)
    capacity_kwp: float = Field(3.0, gt=0, le=1000)
    tilt_deg: float = Field(30.0, ge=0, le=90)
    azimuth_deg: float | None = Field(None, ge=0, lt=360, description="180 = south")
    monthly_consumption_kwh: list[float] = Field(
        ..., min_length=1, max_length=12, description="1 value (every month) or 12 (Jan..Dec)"
    )
    price_tnd: float | None = Field(None, gt=0, description="default: configured price per kWp")
    subsidy_tnd: float | None = Field(None, ge=0, description="default: PROSOL ELEC estimate")


class Estimate(BaseModel):
    site_id: str
    capacity_kwp: float
    weather_years: list[int]
    yearly_kwh: float
    yearly_kwh_p90: float | None = Field(description="a year this bad or worse 1 time in 10")
    specific_yield_kwh_per_kwp: float
    suggested_kwp: float = Field(description="size whose yearly output matches the consumption")
    monthly_kwh: list[float]
    consumption_kwh: list[float]
    solar_share_of_consumption: float | None
    bill_before_tnd: float
    bill_after_tnd: float
    billed_kwh_after: list[float]
    credit_lost_kwh: float
    saving_tnd_per_year: float
    price_tnd: float
    subsidy_tnd: float
    net_price_tnd: float
    payback_years: float | None
    lifetime_years: int
    lifetime_saving_tnd: float
    yearly_saving_tnd: list[float] = Field(
        default_factory=list, description="bill saving of each year of the life (aging panels)"
    )
    assumptions: dict[str, object]


# --- live monitoring (replay simulator, Phase 8) ----------------------------------------


class LiveSite(BaseModel):
    site_id: str
    today: date_ = Field(description="the site's current replay day (local date)")
    day: int = Field(description="replay day number, 1 = first")
    days_total: int
    finished: bool
    replay_start: date_
    replay_end: date_


class LiveAlert(BaseModel):
    site_id: str
    kind: AlertKind
    start: date_
    detected: date_
    first_seen: date_ = Field(description="local date the alert was first reported")
    replay_day: int = Field(description="replay day number it was first reported on")
    end: date_ | None = Field(description="first day back to normal (exclusive)")
    open: bool
    days_to_report: int = Field(description="first_seen - start, in days")
    mean_ratio: float = Field(description="actual / expected during the alert")
    lost_kwh: float = Field(description="whole system; negative for over-performance")
    lost_tnd: float = Field(description="value of lost_kwh at the STEG tariff")


class InjectedFault(BaseModel):
    """A synthetic fault injected into the live stream (start-replay --inject)."""

    site_id: str
    kind: AlertKind
    start: date_
    end: date_ = Field(description="exclusive")
    reached: bool = Field(description="the replay has reached its start day")
    caught: bool = Field(description="a loss alert was reported during the fault")
    days_to_report: int | None = None
    reported_as: AlertKind | None = None


class LiveStatus(BaseModel):
    day: int
    sites: list[LiveSite]
    alerts: list[LiveAlert] = Field(description="newest first (by replay day)")
    test_faults: list[InjectedFault]


class LiveDay(BaseModel):
    date: date_ = Field(description="local date")
    actual_kwh: float
    expected_kwh: float
    ratio: float = Field(description="actual / expected, over the usable hours")
