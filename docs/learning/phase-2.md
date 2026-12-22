# Phase 2: ingestion and data quality

## What was built

The first real package code, in `src/solarops/`, with 45 tests that never touch the
network.

| Module | What it does |
|---|---|
| `config.py` | Loads `configs/sites.yaml` into typed `Site` objects (PVDAQ, Data Prize and simulated sites) and `configs/settings.yaml` (paths, API settings, thresholds). Knows each site's local clock, used to rebuild UTC timestamps. |
| `ingestion/pvdaq.py` | Downloads PVDAQ daily files from S3 in parallel, caches each day on disk, rebuilds UTC from local time where needed, pivots long to wide, maps metric ids to standard columns (`ac_power_w`, `poa_wm2`, `module_temp_c`, `ambient_temp_c`) and resamples to 15 min. Works month by month to keep memory low, and retries downloads that break mid-stream. |
| `ingestion/dataprize.py` | Reads Data Prize site 2107 (wide CSV files) into the same 15-min table: kW to W, °F to °C, local or UTC timestamps depending on the file. |
| `ingestion/openmeteo.py` | Hourly weather from 4 sources: archive (ERA5 reanalysis), historical forecasts (ECMWF IFS), previous runs (the forecast issued 1 and 2 days before each hour) and CAMS air quality (dust, aerosol optical depth). Disk cache, retries, spacing between calls. |
| `ingestion/simulate.py` | pvlib simulation of a typical PV system for the 5 Tunisian cities: sun position, Perez transposition, incidence-angle losses, SAPM cell temperature, PVWatts DC, 14% losses, inverter clipping. |
| `validation/schemas.py` | Pandera schemas for each stage: raw, interim, cleaned, weather, processed. |
| `ingestion/clean.py` | Cleaning rules. Impossible values are removed; suspicious ones are **flagged, not deleted**. Returns a report. |
| `ingestion/build.py` | `build_site(site_id)`: interim, then cleaned, then hourly, then joined with weather, validated and saved to `data/processed/<site>.parquet` with `<site>_quality.json`. A plain function, so a Prefect flow can call it. |
| `scripts/build_processed.py` | Runs `build_site` for all sites or the ones listed. `--refresh` rebuilds the interim tables. |

Run it all with:

```
uv run python scripts/build_processed.py
```

The first run downloads about 2 GB of PVDAQ files and makes a few hundred Open-Meteo
calls. Everything is cached, so the next run takes minutes.

**Outputs:**
- `data/interim/<site>_15min.parquet`: before cleaning
- `data/interim/<site>_15min_clean.parquet`: cleaned, with flags (for Phase 4)
- `data/processed/<site>.parquet`: hourly, for the models
- `data/processed/<site>_quality.json`: the quality report

Each processed table has these columns:
- **Production:** `ac_power_w`, `poa_wm2`, module and ambient temperature
- **Flags:** `flag_night`, `flag_outlier`, `flag_stuck`, `flag_ratio`, `flag_outage`, `flag_clipped`, `flag_filled`, plus `is_valid`
- **Observed weather:** `ghi_wm2`, `dni_wm2`, `dhi_wm2`, `gti_wm2`, `temp_air_c`, `wind_speed_ms`, rain…
- **Historical forecasts:** `hfc_*`
- **Previous runs:** `*_d1`, `*_d2`
- **Air quality:** `dust_ugm3`, `aod_550`

## Key decisions and why

**Two resolutions: 15 min for interim data, 1 h for processed data.** Open-Meteo is
hourly, so the models (which join production with weather) work hourly. Fault detection
in Phase 4 benefits from finer data, so the cleaned 15-min tables are kept too. The
alternative, 1 h everywhere, would lose short events such as a passing shadow or a
short trip.

**Bins are labelled by their END.** Open-Meteo's hourly radiation is the average of the
*preceding* hour, labelled at the hour's end. Production uses the same convention, so
the 13:00 row describes 12:00-13:00 in both tables. Mixing conventions shifts everything
by half an hour, which a model would silently learn around. For the same reason, sun
positions are computed at the middle of each bin.

**Flag instead of delete.** Outages, partial faults and odd AC/POA ratios are exactly
what Phase 4 must detect, so cleaning keeps them and marks them. Only physically
impossible values become NaN: AC above 1.2 × capacity, POA above 1,500 W/m², or a frozen
logger. Models train on `is_valid`.

**Only short gaps are filled (≤ 1 h).** Interpolating a 3-hour gap invents a
production curve. pandas' `interpolate(limit=4)` would still fill the first hour of a
long gap, so the code measures each gap's length first and fills only short ones.

**Site 2107 was added for the forecast model.** Open-Meteo only has forecasts with true
lead times (Previous Runs) from 2024. Only 2107 has production data that late (to Dec
2025). The 4 PVDAQ systems end in 2020-2023, so for them only the historical forecasts
exist. Those use the first hours of each run, so their errors are too small for a 24-48 h
horizon.

**Config in YAML, plain functions, models as files later.** This leaves clean hooks for
your MLOps layer: DVC can track `data/processed/`, and Prefect can call `build_site`.

## Results

**A timestamp bug in PVDAQ itself.** For 1423 and 1403, the irradiance-weighted centre
of clear days fell 55-65 min *before* solar noon every summer, and on time every winter,
in every year checked. Their loggers keep standard time all year, but PVDAQ's
`utc_measured_on` was computed as if they followed DST. A new site flag,
`utc_from_local`, rebuilds UTC from local standard time. After the fix, both are within
5 min of solar noon in every season. Final check: for all 5 measured sites, measured POA
correlates best with Open-Meteo's tilted irradiance at lag 0 (r = 0.93-0.98).

**Data quality (daytime 15-min rows):**

| Site | Period | AC missing | Outage days | Clipped | Valid (15 min) | Valid (hourly) |
|---|---|---|---|---|---|---|
| 1423 (NV) | 2015-11 to 2023-02 | 19.4% | 0 | 0.2% | 80.6% | 82.3% |
| 1418 (NV) | 2015-06 to 2020-05 | 9.2% | 126 | 0.2% | 79.1% | 77.4% |
| 1403 (FL) | 2014-12 to 2020-06 | 38.2% | 477 | 0.1% | 61.6% | 62.7% |
| 4 (CO) | 2007-08 to 2023-02 | 11.3% | 396 | 0.2% | 73.5% | 74.4% |
| 2107 (CA) | 2017-01 to 2025-12 | 1.4% | 10 | 1.2% | 82.6% | 78.9% |

There were almost no outliers or stuck values. The data's problems are mostly *missing*
data and *outages*, not wrong values.

**Weather coverage of the processed hours:**
- **Observed weather (archive):** 100% for every site.
- **Historical forecasts:** 40-100%. They only start in 2017.
- **Previous runs:** about 20%, and only for 2107 and the Tunisian sites, from March 2024.
- **Air quality:** from August 2022 only.

**Simulated yield, Tunisian sites (2017-2025 average):**

| Site | kWh/kWp per year |
|---|---|
| Tunis | 1,597 |
| Bizerte | 1,616 |
| Sfax | 1,722 |
| Gabès | 1,767 |
| Tozeur | 1,772 |

That's plausible for a 30° south-facing array, about 0.75 PR.

## Limitations and known issues

- The ratio flag (AC/POA below 0.3 × capacity) is deliberately loose. It does not catch
  the 2016 half-output fault at 1423 (ratio about 0.45). Finding such faults is Phase 4's
  job.
- Outage days are flagged as whole days. A morning-only outage shows up as
  `flag_ratio` hours instead.
- Previous-runs data covers about 21 months for one real site (2107). That's enough to
  train and test a forecast model, but with one year of test data at most.
- The pvlib simulation uses a generic system (PVWatts, typical losses) and archive
  weather. It is a plausible Tunisian site, not a real one.
- Air temperature for the Tunisian sites comes from the weather columns, so their
  `ambient_temp_c` is empty.
- 1403's PR is lower than 1423's, its twin's (seen in Phase 1). The cause is unknown and
  it isn't corrected.
- Two pre-existing scripts (`download_pvdaq_metadata.py`, `explore_pvdaq_bucket.py`)
  still fail ruff. They were left untouched.

## Interview questions

1. **How do you know your timestamps are right?**
   Three checks. The data's own UTC offsets. The irradiance-weighted centre of clear
   days compared with solar noon, which is physics and needs no metadata. And the
   correlation of measured POA with an independent weather source at shifted lags,
   where the best lag must be 0. The second check found a real bug in PVDAQ's UTC
   column for two systems.
2. **Why label hourly bins by their end?**
   Open-Meteo radiation is the mean of the preceding hour, labelled at the hour's end.
   Production must use the same convention, or every hour is compared with weather
   shifted by 30-60 minutes.
3. **Why flag bad data instead of deleting it?**
   Because the "bad" data includes the faults the product must detect. Training uses
   `is_valid`. Fault detection uses the flagged rows. Only physically impossible values
   are removed.
4. **What is the difference between historical forecasts and previous runs, and why
   does it matter?**
   Historical forecasts stitch together the first hours of each run, so they are almost
   nowcasts. Previous runs give the forecast issued N days earlier. Training a 24-48 h
   model on the first would give over-optimistic errors, a form of leakage.
5. **How do you handle API limits and flaky networks?**
   A disk cache, so nothing is downloaded twice. HTTP retries with backoff for 429 and
   5xx. Extra retries for responses that break mid-read. A pause between real calls.
   Yearly chunks for long periods.

## Try it yourself

1. In `configs/sites.yaml`, set `utc_from_local: false` for `pvdaq_1423` and run
   `uv run python scripts/build_processed.py --refresh pvdaq_1423`. Then compute
   `d.poa_wm2.corr(d.gti_wm2.shift(lag))` for lags -1, 0 and 1 on summer months only.
   Which lag wins now? Put the flag back afterwards and rebuild.
2. In `configs/settings.yaml`, change `cleaning.max_gap_fill` from `1h` to `3h`, rebuild
   one site and compare `flag_filled` and `valid_share_of_daytime` in its quality
   report. Would you trust a 3-hour interpolation for training?
