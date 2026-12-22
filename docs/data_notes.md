# Data notes: NREL PVDAQ

Quirks found in Phase 1, and how Phase 2 (ingestion and cleaning) will handle each one.
Scripts that produced these findings are in `scripts/`; numbers come from
`data/interim/pvdaq_candidates.csv` and `data/interim/sample_week_checks.csv`.

## Metadata (system, site, mount, metrics tables)

| Quirk | Example | Handling |
|---|---|---|
| Numbers stored as text, empty string for missing | `system.power = "1153.488"`, `mount.tilt = ""` | `pd.to_numeric(..., errors="coerce")` after replacing `""` with `None` |
| Placeholder dates | `ended_on = 1960-01-01 00:00:00` | treat as missing |
| `started_on` / `ended_on` do not match the data | most systems have no `ended_on` | get the real period by listing the S3 `year=` / `month=` folders |
| Bogus partition folder | system 50 has a `year=1822` folder | ignore years before 1990 |
| `system.power` has no unit | `6.0` for system 1423 | it is **kW DC**: peak AC power is 85-96% of it on good systems |
| `sensor_name` is not standardised | AC power is `ac_power`, `W_avg`, `ac_power_hW`, `inv1_ac_power`... | select sensors by `common_name` (`AC power`, `Irradiance POA`, ...) and record the chosen `metric_id`s in `configs/sites.yaml` |
| Sensor names can lie about units | 1418 `ambient_temp_F_TempF` is in degrees C (units column says C, values 23-42 in July) | trust the `units` column and check value ranges, not names |
| Several AC power metrics per system | 1418: 3 inverters + a total (`calc_details = "ac_power_1_KwAC+..."`) | use the total if it exists, else sum the inverters |
| A system total can appear only in later years | 1423 total `5377` is missing from the July 2019 sample | sum inverters 4854 + 4860 |
| Several mounts per system | rare, but present | prefer single-mount systems (one tilt / azimuth) |
| Only 2 of 157 systems are tracking | `mount.tracking = "t"` | skip trackers (our models assume fixed panels) |

## Production data (`pvdata/system_id=<id>/year=/month=/day=/`)

| Quirk | Example | Handling |
|---|---|---|
| Long format | columns `measured_on, utc_measured_on, metric_id, value` (no `system_id`: it is in the folder name) | pivot to wide with `pivot_table`, averaging duplicates |
| Duplicate timestamps | Agassi Academy systems (34, 1276, 1277): 192 zero-length steps in one week | average duplicates; these systems were not chosen |
| Sampling interval differs per system | 1 min (1423, 1403, 4), 15 min (1418), 5 min (1200), 12 s (1283) | resample everything to one common interval in Phase 2 |
| Sampling interval changes over time within a system | 1418: 15 min until 2018, then 5 min; system 4: 15 min in 2007-2009, then 1 min | never assume one interval per system; compute energy with the actual time step (or after resampling) |
| `measured_on` timezone is inconsistent | 1418 follows DST; NREL Golden systems (4, 50) use MST (UTC-7) all year | per-site `local_time_dst` in `sites.yaml` |
| **`utc_measured_on` is wrong for some systems** (found in Phase 2; Phase 1 said "always use it", which was wrong) | 1423 and 1403: the irradiance-weighted centre of clear days was 55-65 min before solar noon every summer and on time every winter. Their loggers keep standard time all year, but PVDAQ's UTC conversion applied DST | `utc_from_local: true` in `sites.yaml`: UTC rebuilt from local standard time. Check: measured POA vs Open-Meteo tilted irradiance now correlates best at lag 0 for every site |
| `utc_measured_on` is sometimes completely empty | system 4, days in 2016-2018: every row is `NaT` | rebuild UTC from `measured_on` and the system's local clock (`local_time_dst` in `sites.yaml`): IANA zone if DST, fixed `Etc/GMT+7` otherwise |
| Negative power at night | 1403 inverters: about -95 W each; system 34: -200 to -900 W; system 50: -3 W | clip AC power to >= 0, or set night values to 0 |
| Positive power at night (offset) | 1420: +100 W every night | subtract the night baseline or set night to 0 |
| Negative irradiance | POA down to -10 W/m² at night (sensor offset) | clip to >= 0 |
| Broken sensors for long periods | system 50 POA in July 2019: -1340 to 66 W/m², 61% missing | quality flags per sensor and per day; reject days with PR far outside the physical range |
| Missing daytime values | 34 / 1276: 22% of daytime AC values missing; 1418: AC missing 36% of the time | record completeness per day; fill short gaps only |
| Missing timestamps | 1367: 33% of 1-min timestamps absent in the sample week | same |
| Possible clipping | 1420 peaks at 99.6% of its 30 kW rating | flag points at the inverter limit; check Phase 2 rules on this system |
| Impossible temperatures | 1403 module temperatures of 450-700 °C in early 2015 | range checks per sensor (-40 to 90 °C for modules) before averaging |
| Long outages with sensors still running | 1403: AC = 0 for all of 2015 while POA is fine; system 4: AC near 0 through 2017; no data at all for system 4 in 2010 and 1423 in mid-2018 / 2020 | flag days with POA but no AC as outages; exclude from training, keep for fault-detection tests |
| Real partial faults | 1423 spring 2016 and 1403 late 2018 - early 2019: PR about half of normal (one of two inverters down) | useful real examples for Phase 4 fault detection |
| POA sensor may not match the array orientation | 1418 (azimuth 138°): AC rises earlier in the morning than POA on clear days | check sensor orientation against pvlib transposition in Phase 3 |
| PR level differs between "identical" systems | 1403 (FL) median PR 0.70 vs 1423 (NV) 0.85, same design | heat, humidity and sensor calibration; models are trained per site |

## Two lessons from the history sample

- **Daily energy is sensitive to missing data, PR is not.** Missing timestamps lower
  energy and insolation by the same share, so their ratio stays right while energy alone
  looks like a big drop. Use PR (or completeness-corrected energy) to compare days.
- **Raw PR has a seasonal cycle caused by temperature.** Hot modules are less efficient,
  so PR drops every summer. In Las Vegas summer is also the dry season, so this looks like
  soiling. After correcting for module temperature (-0.4 %/°C), 1423's PR is flat
  (about 0.91-0.93): little visible soiling. 1418, a commercial site, still shows dips that
  recover after rain. That is a soiling hint, but weekly sampling is too sparse to prove it.

## 2023 Solar Data Prize sites

A different layout: one folder per site, `data/*.csv` (wide CSV, one file per sensor group)
and `metadata/<id>_system_metadata.json`.

| Site | Where | Size | Fit for SolarOps |
|---|---|---|---|
| 2105 | Maui, HI, 110 kW roof, tropical | 208 MB | no: tilt/azimuth "varies", GHI only (no POA), inverter energy not power |
| 2107 | Arbuckle, CA, 893 kW, fixed 25° south | 1.1 GB | **possible**: POA, ambient temp, per-inverter AC power, 2017-2025. A good later addition |
| 7333 | California, 257 MW trackers | 421 GB | no: trackers, far too big |
| 7333_5_min | same site, 5-min extract | 34 GB | no: trackers |
| 9068 | Kersey, CO, 4.7 MW trackers | 2 GB | no: trackers |
| 9069 | Social Circle, GA, 38.7 MW fixed 20° | 25.5 GB | no for now: very large, thousands of per-string files |

Other Data Prize quirks: timestamps are local (`measured_on`) in most files, but the 2025
files of 2107 use `utc_measured_on`; 2107's metadata says its timezone is "PST8PDT";
there are `_v1` duplicates of some files.

## Environment

Windows Smart App Control can block compiled library files (`ImportError: DLL load
failed ... stratégie de contrôle d'application`):

- `scipy.special` (imported by pvlib) was blocked once, then loaded fine on the next run.
- `scipy.fftpack.convolve` stayed blocked (not used by pvlib's main functions).
- `pyarrow._csv` was blocked when pandas fell back to pyarrow's dataset reader, which
  happens when the parquet path does not exist. Reading existing files works.

If this error appears, retry once, then check which module is blocked.

## Found in Phase 2

| Quirk | Example | Handling |
|---|---|---|
| Downloads break mid-stream | S3 `IncompleteRead` on long runs; Open-Meteo `ChunkedEncodingError` and read timeouts | retries with backoff around the read itself (the HTTP-level retries do not cover a body that breaks while being read) |
| pandas 3 uses microsecond timestamps | `datetime64[us, UTC]` instead of `[ns]` | schemas check "tz-aware UTC", not a resolution |
| Months without any data leave holes in the time index | system 4 in 2010 | put the 15-min table on a complete grid before cleaning |
| Data Prize 2107: units and clock | AC in kW, ambient in °F; local time follows DST (checked against solar noon: within 10 min in all seasons, 2018-2025); 2025 files use UTC | converted in `ingestion/dataprize.py` |
| 2107 has one 1.78 MW spike in 2018 (2 x its 893 kWp) | otherwise its AC tops out at 707 kW (inverter limit) | removed as an outlier; clipping at 707 kW flagged |
| Open-Meteo coverage | IFS historical forecasts complete from 2017-01; ECMWF previous runs from about 2024-03-06; CAMS air quality from 2022-08 | `weather_for()` only requests each source inside its period; other hours are NaN |
