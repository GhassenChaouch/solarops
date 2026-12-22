"""Pandera schemas: the contract each stage of the data pipeline must meet.

    raw PVDAQ (long)  ->  interim 15-min  ->  cleaned 15-min  ->  processed hourly
                                                    weather  ->  /

Each schema checks types, a UTC tz-aware and unique time index, and physical ranges.
Validation runs inside the pipeline, so a broken file fails loudly instead of quietly
producing a bad model later.
"""

import pandas as pd
import pandera.pandas as pa


def _is_utc(values: pd.Series) -> bool:
    # Pandera passes the index as a Series. Any resolution is fine (pandas 3 defaults
    # to microseconds), but it must be tz-aware and in UTC.
    return isinstance(values.dtype, pd.DatetimeTZDtype) and str(values.dt.tz) == "UTC"


def _is_datetime(series: pd.Series) -> bool:
    return pd.api.types.is_datetime64_dtype(series)


def _time_index(*extra: pa.Check) -> pa.Index:
    return pa.Index(
        None,
        name="time",
        unique=True,
        checks=[
            pa.Check(_is_utc, error="time index must be tz-aware UTC"),
            pa.Check(lambda idx: idx.is_monotonic_increasing, error="time index not sorted"),
            *extra,
        ],
    )


UTC_TIME = _time_index()


def _float(low: float | None = None, high: float | None = None, nullable: bool = True) -> pa.Column:
    checks = []
    if low is not None:
        checks.append(pa.Check.ge(low))
    if high is not None:
        checks.append(pa.Check.le(high))
    return pa.Column(float, checks=checks, nullable=nullable)


# PVDAQ daily file as downloaded (long format). utc_measured_on can be fully empty.
raw_pvdaq_long = pa.DataFrameSchema(
    {
        "measured_on": pa.Column(None, pa.Check(_is_datetime, element_wise=False)),
        "utc_measured_on": pa.Column(
            None, pa.Check(_is_datetime, element_wise=False), nullable=True
        ),
        "metric_id": pa.Column(int, coerce=True),
        "value": pa.Column(float, nullable=True, coerce=True),
    },
    strict=False,
)

# After pivot + standardize + 15-min resample, before cleaning: values can still be
# wrong (negative power at night, broken sensors), so only types and index are checked.
interim_15min = pa.DataFrameSchema(
    {
        "ac_power_w": _float(),
        "poa_wm2": _float(),
        "module_temp_c": _float(-40, 90),  # impossible values removed per sensor already
        "ambient_temp_c": _float(),
    },
    index=UTC_TIME,
    strict=True,
)

FLAG_COLUMNS = [
    "flag_night",
    "flag_outlier",
    "flag_stuck",
    "flag_ratio",
    "flag_outage",
    "flag_clipped",
    "flag_filled",
]

# After cleaning: physical ranges hold, and each row says why it may be unusable.
cleaned = pa.DataFrameSchema(
    {
        "ac_power_w": _float(0),
        "poa_wm2": _float(0, 1500),
        "module_temp_c": _float(-40, 90),
        "ambient_temp_c": _float(-40, 55),
        **{flag: pa.Column(bool) for flag in FLAG_COLUMNS},
        "is_valid": pa.Column(bool),
    },
    index=UTC_TIME,
    strict=True,
)

# Open-Meteo hourly weather (archive or forecasts), our column names.
weather = pa.DataFrameSchema(
    {
        r"^(hfc_)?(ghi|dni|dhi|gti)_wm2(_d\d)?$": pa.Column(
            float,
            checks=[pa.Check.ge(0), pa.Check.le(1500)],
            nullable=True,
            regex=True,
            required=False,
        ),
        r"^(hfc_)?temp_air_c(_d\d)?$": pa.Column(
            float,
            checks=[pa.Check.ge(-60), pa.Check.le(60)],
            nullable=True,
            regex=True,
            required=False,
        ),
        r"^(hfc_)?wind_speed_ms(_d\d)?$": pa.Column(
            float,
            checks=[pa.Check.ge(0), pa.Check.le(75)],
            nullable=True,
            regex=True,
            required=False,
        ),
    },
    index=UTC_TIME,
    strict=False,
)

# Final per-site table used by the models: hourly, production + weather on one index.
processed = pa.DataFrameSchema(
    {
        "ac_power_w": _float(0),
        "poa_wm2": _float(0, 1500),
        "is_valid": pa.Column(bool),
        "ghi_wm2": _float(0, 1500),
        "temp_air_c": _float(-60, 60),
    },
    index=_time_index(
        pa.Check(lambda values: (values.dt.minute == 0).all(), error="not on the hour")
    ),
    strict=False,
)
