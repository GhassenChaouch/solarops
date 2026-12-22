# Phase 1: choosing the systems

## What was built

Everything is in `scripts/`: this phase explores the data, it does not build the app yet.
The reusable parts (download, pivot, UTC handling) move into `src/solarops/ingestion/` in
Phase 2.

| File | What it does |
|---|---|
| `scripts/find_pvdaq_candidates.py` | Joins the PVDAQ metadata tables (system, site, mount, metrics), cleans them (text to numbers, placeholder dates), lists each system's real data months in S3, scores every system and writes `data/interim/pvdaq_candidates.csv`. |
| `scripts/explore_data_prize_sites.py` | Surveys the 6 Solar Data Prize sites: files grouped by type, sizes, metadata, and the first rows of each CSV read with S3 *range requests* (only the first 16 KB). |
| `scripts/download_sample_week.py` | Downloads one summer week + two winter days per candidate (cached), pivots long to wide with a UTC index, and checks interval, timezone offsets, peak vs capacity, night values, gaps and clipping. Also holds `pivot_wide` and `to_utc`, which rebuilds UTC from local time when it is missing. |
| `scripts/download_history_sample.py` | For the chosen systems, one day per week over the whole history: daily energy, POA insolation, performance ratio (PR), temperature-corrected PR, data coverage, and rain from Open-Meteo (cached). Reads the systems from `configs/sites.yaml`. |
| `configs/sites.yaml` | Now lists the 4 chosen systems with location, orientation, capacity, data period, interval, DST behaviour and metric ids. |
| `notebooks/01_explore_pvdaq.ipynb` | Clear vs cloudy day, one month, full history, soiling vs rain. Figures in `docs/figures/phase1/`. |
| `docs/data_notes.md` | Every data quirk found, and how Phase 2 will handle it. |

Dependencies added: `matplotlib` (plots) and, in the dev group, `nbconvert` + `nbformat`
(build and run the notebook from the command line).

## Key decisions and why

**The 4 systems**

| System | Why it was chosen |
|---|---|
| **1423** RTC NV Baseline, Las Vegas (hot desert, BWh) | The cleanest data: 1-min, about 97% complete, 2015-2023, a pyranometer plus 2 reference cells, 8 module temperatures. Same climate class as southern Tunisia (Tozeur, Gabès). |
| **1418** Clark County Desert Breeze, Las Vegas (BWh) | A 42 kW commercial system, the size of a typical Tunisian installer job. It has the clearest soiling hints (see Results). Its data is messier: 15-min then 5-min, gaps. |
| **1403** RTC FSEC Baseline, Cocoa FL (humid, Cfa) | The same design as 1423 in a rainy climate. A control site: if a "soiling" signal shows up here too, it is probably not soiling. Has real fault periods. |
| **4** NREL x-Si 1, Golden CO (cold semi-arid, BSk) | The longest history (2007-2023), snow in winter, and the interval changes over time: a good test for robust ingestion. |

Backup: **1420** (Las Vegas, 30 kW): peaks at 99.6% of rating, a clipping example.

**Scoring instead of picking by hand.** A simple, explainable score (+3 POA, +2 module
temperature, +1 ambient temperature, +1 per year of data up to 6, -5 tracking,
-2 several mounts) ranks the 101 usable systems. 25 systems score 11 or more, so the
score only gives a shortlist. The final choice used the sample-week checks and climate.
Alternative: a weighted data-quality metric over the full history. That would be more
precise, but too much to download on day 1.

**Real data period from S3, not from metadata.** `started_on` / `ended_on` are often
wrong or placeholders. Listing the `year=/month=` folders is cheap (about 1,000 small
requests, cached) and shows what actually exists.

**`common_name` instead of `sensor_name`.** Sensor names differ between systems
(`ac_power`, `W_avg`, `ac_power_hW`...). Common names are standard (`AC power`,
`Irradiance POA`).

**Data Prize sites: explored, not chosen.** Only 2107 (Arbuckle, CA, 893 kW, fixed) is a
good fit. The others are trackers, lack POA, or are huge (7333 alone is 421 GB). 2107 uses
a different file layout (wide CSVs), so adding it means a second ingestion path. It is
noted as a possible addition.

**One day per week for the history.** All the 1-min data would be several GB. Weekly
samples show seasons, gaps, outages and long trends with about 1,800 small files.

**Performance ratio as the main health metric.** PR = AC energy / (POA insolation ×
capacity). It removes the weather, so days and sites can be compared.

## Results

- **Candidates:** 157 systems, 101 with AC power and data in S3, 59 with POA, 2 trackers.
- **`system.power` is kW DC.** On good systems, peak AC power is 85-96% of it.
- **Timestamps:** `measured_on` follows DST for the NV and FL systems, but the NREL Golden
  systems use MST all year. On some old days `utc_measured_on` is completely empty. So:
  use UTC, and rebuild it from local time when needed.
  **Correction (Phase 2):** for 1423 and 1403 the UTC column itself is wrong in summer
  (1 h early): their loggers keep standard time all year. See `docs/learning/phase-2.md`.
- **Intervals:** 1 min, 5 min, 15 min, even 12 s, and they change over time within a system.
- **Median PR (weekly sample):** 1423: 0.85, 1418: 0.83, 1403: 0.70, system 4: 0.77.
- **Typical yield (median kWh/day per kWp):** 1423: 5.9, 1418: 4.3, system 4: 4.3,
  1403: 2.9. The 1403 figure is pulled down by long outages.
- **Real faults found:** 1423 in spring 2016 and 1403 from late 2018 to early 2019 have a
  PR of about half normal (one of two inverters down). 1403 also has a full year of
  AC = 0 (2015) and system 4 has near-zero output through 2017.
- **Soiling (clear days, PR the week after ≥ 5 mm of rain minus PR after a dry week):**

  | System | Raw PR difference | Temperature-corrected difference |
  |---|---|---|
  | 1423 (desert) | +0.052 | +0.020 |
  | 1418 (desert) | +0.017 | -0.010 |
  | 1403 (rainy) | -0.034 | -0.033 |

  Most of the raw "rain effect" at 1423 is temperature: rain falls in the cool season.
  After correction, 1423 is flat. 1418 shows dips that recover after rain in the plot
  (`soiling_pr_vs_rain.png`), but the median difference is about zero. **Conclusion:**
  there is no strong real soiling signal at weekly resolution. Phase 2 will check 1418
  with daily data. Phase 4 injects simulated soiling anyway, so the project does not
  depend on finding it in the real data.

## Limitations and known issues

- The history is sampled one day per week, so short events and exact soiling dates are
  missed.
- The temperature correction uses a typical coefficient (-0.4 %/°C), not each module's
  datasheet value, and module temperature is averaged over the sensors.
- The rain data is from Open-Meteo's reanalysis on a grid of about 10 km, not a rain
  gauge at the site.
- The candidate score is hand-made. Its weights are a judgement, not a fitted model.
- 1418's POA sensor may not face the same way as its panels (AC rises before POA in
  the morning). This is unconfirmed.
- 1403 runs at a lower PR than its twin 1423, and the cause is unknown (heat, humidity
  or sensor calibration).
- Windows Smart App Control blocked some compiled library files (scipy, pyarrow) on
  first load. A retry worked for scipy (see `docs/data_notes.md`).
- Two pre-existing scripts (`download_pvdaq_metadata.py`, `explore_pvdaq_bucket.py`) fail
  ruff (a long line, missing final newline). They were left untouched.

## Interview questions

1. **Why did you choose these systems?**
   Complete sensors (AC power, POA, temperatures), a long history and fixed panels, plus
   a climate mix. Two desert sites match southern Tunisia. A rainy twin acts as a control
   for soiling. A long cold-climate site tests robustness.
2. **How do you know `system.power` is in kW and DC?**
   It's a unitless field, so I compared it with the measured peak AC power in a sunny
   week. Peak AC was 85-96% of it, which is what inverter and DC losses give for a
   DC rating.
3. **What is a performance ratio and why use it?**
   Energy produced divided by the energy the panels would give at nameplate efficiency
   with the measured sunlight. It removes the weather, so days and sites can be compared.
   It is also insensitive to missing timestamps, unlike raw daily energy.
4. **Your raw PR rises after rain. Isn't that soiling?**
   Not necessarily. In the desert the rainy season is also the cool season, and cooler
   modules are more efficient. After correcting for module temperature, most of the
   effect at 1423 disappeared. Confounding variables have to be removed before calling
   a cause.
5. **How did you handle timezones?**
   Everything is stored in UTC. Local time is inconsistent across systems (some follow
   DST, some don't), and the UTC column is sometimes empty. When it is, I rebuild it from
   local time using each system's known clock: an IANA zone or a fixed offset.

## Try it yourself

1. In `scripts/find_pvdaq_candidates.py`, change `POINTS["tracking"]` from -5 to 0 and run
   it again (it uses the S3 cache, so it is fast). Do the 2 tracking systems move up?
   Why does this project penalise them?
2. In `scripts/download_history_sample.py`, change `TEMP_COEFF_PER_C` from -0.004 to 0
   (no correction), rerun it and rerun the notebook. Watch the seasonal wave in 1423's
   "corrected" PR come back.
