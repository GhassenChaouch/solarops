# Phase 8: Prefect flows and the replay simulator

Until now everything was batch: `dvc repro` rebuilds the whole history at once. A real
installer works differently: every morning, yesterday's data arrives from each site and
problems must be reported **that day**. PVDAQ is historical only, so there is no live
feed. This phase adds:
- a **replay simulator**, which feeds the past back one day at a time behind a
  virtual clock;
- **Prefect flows**, which run the daily monitoring and the monthly training on a
  schedule, with retries, logs and a run history in a web UI.

## What was built

| File | What it does |
|---|---|
| `src/solarops/pipelines/replay.py` | The simulator, as plain functions: virtual clock, daily batches, replay model, scoring, alert log. |
| `src/solarops/pipelines/flows.py` | The Prefect flows: `start-replay`, `daily-monitoring`, `replay` (fast-forward) and `training`. |
| `configs/pipelines.yaml` | Replay sites and length, detection window, fault injection, schedules (cron, Tunis time). |
| `scripts/run_replay.py` | Run the flows from the command line: `start [--inject]`, `day`, `days N`. |
| `scripts/serve_flows.py` | Serve the flows on their schedules (long-running process). |
| `src/solarops/api/` | `GET /live` (virtual day, sites, alert log, test-fault outcomes) and `GET /live/daily` (produced vs expected per day). |
| `src/solarops/dashboard/views/live.py` | The **Live monitoring** page, first in the Monitor section. |
| `tests/test_replay.py`, `tests/test_api_replay.py` | 12 tests: clock, local days, leakage guard, gap-aware fault planning, alert merging, stage order, one real flow run, and the two endpoints. |

**What one replay day does** (`daily-monitoring`, for each of the 4 replay sites):

```
advance the clock (day N -> N+1)
  ingest   today's hourly rows -> data/live/batches/<site>/<date>.parquet
           checked with the Pandera "processed" schema       (task, 2 retries)
  score    expected power from the replay model (+ the injected fault, if planned)
           -> appended to data/live/expected/<site>.parquet  (task)
  detect   the Phase 4 detector on the last 90 days
           -> new alerts merged into data/live/alerts.csv    (task)
report     new alerts as a table in the Prefect UI, in client words, with kWh and TND
```

**The `training` flow** runs `dvc repro` one stage at a time (`build@<site>` x 10, then
`train`, then `monitor`), each stage a Prefect task, then `dvc push`, then shows which
MLflow version is the champion of each registered model.

**Schedules** (`scripts/serve_flows.py`, Africa/Tunis time): daily monitoring at 06:00,
training on the 1st of each month at 03:00. `replay` and `start-replay` are manual
(the "Run" button in the UI).

**The Live monitoring page** (dashboard, Monitor section) shows the replay the way a
client would follow a daily monitoring service:
- a banner that says plainly it is a demo replay, and which day of 365;
- installations watched, problems new in the last 7 days, open problems, value lost;
- one card per installation: its replay date, and "Needs attention" or "All good";
- the problems **as they were reported**: replay day, start, days until reported, energy
  and cost, what to do;
- produced vs expected energy per day for the last 60 replay days, with a mark on the
  day each problem started;
- "How do we know it works?": the injected test faults, whether each was caught, how
  fast, and as what. Folded for a client, open in the technical view.

## Key decisions and why

**Prefect = when, DVC = what, MLflow = what came out.** Prefect does not decide what
needs rebuilding: the training flow asks DVC, stage by stage. Prefect adds the schedule,
retries, a timeline of every run, and a clear red mark when something fails. The work
stays in plain functions, so every step still runs without Prefect.

**A replay model, to avoid leakage.** The Phase 3 performance models were trained on
every valid hour, including the replay year. Judging those days with them would be
cheating: the model has already seen them, so its expectation is too good and real
problems shrink. `start-replay` trains a replay model per site on data that ends the day
before the replay start, and logs it to MLflow (experiment `solarops-replay`).

**Each site replays its own last year.** The sites' data ends at different dates
(pvdaq_1418 in 2020, dataprize_2107 at the end of 2025), so "day 1" is each site's own
first replay day. pvdaq_1403 is left out: its data is mostly missing.

**A trailing window, not the whole history.** Each day the detector looks at the last
90 days (60 are needed for the healthy reference). That keeps a replay day at about
0.2 seconds per site and is what a real daily job would do.

**The alert log is a merge, not an append.** The detector reruns every day on a moving
window, which creates three kinds of noise, each handled in `merge_alerts`:
1. *The same problem every day.* An alert that overlaps a logged one of the same site
   and direction (a loss, or a gain) updates it instead of adding a new one.
2. *The cause gets clearer.* Shading often shows first as "partial loss" and becomes
   "shading" a day later, once the hour-by-hour pattern is visible. The logged alert's
   cause is updated; `first_seen` keeps the day it was first reported.
3. *The past rediscovered.* When the window moves, an old event near its start can look
   "detected" again. A live monitor only reports what it detects now, so an alert is
   new only if its detection day is at most 7 days before today. Not 1-2 days: with
   more data, the detector sometimes dates a detection a few days back (a real
   loss on dataprize_2107 was dropped with a 2-day limit).

**Problems in the known history are not news.** The 90 days before the replay start
are scored at `start-replay`, and their alerts are logged as seen the day before
day 1. Otherwise day 1 would "report" January's snow.

**Synthetic faults only where there is data.** Real sites have long gaps (pvdaq_4 has
no valid data from mid-May to mid-June 2022). A fault injected into a gap cannot be
seen, so the planner picks a start day that has data and is followed by at least 80 %
of a month of data.

**One failing site does not stop the day.** Each site runs in its own `try`: a corrupt
batch marks that site as failed in the summary and in the logs, and the other sites
continue. `ingest` has retries (in real life it reads a remote upload); scoring and
detection do not, because retrying a bug changes nothing.

**`serve` instead of work pools.** `flow.serve` runs the schedules inside one Python
process: no work pool or worker to set up. It is the simplest correct setup for one
machine, and in Docker it becomes one container. Work pools are for running flows on
other infrastructure (Kubernetes, cloud jobs), which this project does not need yet.

**FastAPI pinned down to 0.165.** The Prefect server (3.9.9) requires FastAPI
0.165.x. The project's `fastapi>=0.168.4` came only from being the latest version in
Phase 5, so the floor was lowered and the API tests confirmed nothing depended on it.

## Results

Full-year replay: 4 sites × 365 days, one injected test fault per site, run through
the Prefect server (`run_replay.py start --inject`, then `days 365`): **12.7 minutes**,
about 0.5 s per site per day including Prefect's bookkeeping.

**Injected test faults: 4 of 4 caught.**

| Site | Test fault | Reported after | Reported as |
|---|---|---|---|
| pvdaq_1418 | dead inverter, 2 days | same day | dead inverter |
| pvdaq_4 | shading, 20 days | same day | shading |
| pvdaq_1423 | shading, 68 days | 1 day | shading |
| dataprize_2107 | shading, 41 days | 3 days | partial loss |

The 2107 one needs a caveat. The alert that "caught" it started on Apr 2, nine days
before the fault, so a real loss was already under way and the fault made it larger.
The table counts it as caught because it was first reported after the fault began.

**Alerts raised live: 26**, newest first on the Live page.
- pvdaq_4 (Golden, CO): 10 snow, all reported the same day, plus the test shading.
- pvdaq_1418: the test dead inverter, plus 3 over-performance (data checks).
- pvdaq_1423: the test shading, plus 2 data checks.
- dataprize_2107: 3 partial losses, 1 soiling (open at the end of the year) and
  4 data checks. Its biggest real loss: Apr 2 – Jun 25, about 19,500 kWh, or
  6,650 TND at the STEG tariff.
- Loss alerts in total: about 31,000 kWh, 10,600 TND. Median time to report a loss:
  **0 days**. The slowest was 12 days (2107, Apr 2).

**Bugs the replay found in the alert log** (each one fixed and covered by a test):
1. Day 1 announced old history alerts as new. Fix: seed the log with the history.
2. The 90-day moving window rediscovered old events as "new". Fix: ignore detections
   more than 7 days old. 2 days was too strict and dropped a real 2107 loss.
3. One fault became two alerts as its cause was refined (partial loss, then shading).
   Fix: match on direction (loss or over-performance), not on cause.
4. A re-detection that overlapped several logged alerts updated all of them, so
   three 2107 data checks got the same end date and size. Fix: update only the closest
   one. A first attempt merged them into one and moved its start back, which made
   alerts look 29–42 days late. It was reverted.
5. Faults injected into data gaps were invisible. Fix: plan faults only on days with
   measured data.

## Limitations and known issues

- **Overlapping data checks on 2107 in July.** Two over-performance alerts (Jul 6 and
  Jul 13) describe the same episode and were reported 18–21 days after their start:
  the detector kept moving its start date back. Harmless (a data check, not a loss)
  but untidy.

- **Model drift masks faults.** When the replay model is biased for a site (pvdaq_1423
  produced 5-8 % more than expected in spring 2022), an "over-performance" alert stays
  open for weeks, and the Phase 4 detector handles one open alert at a time, so a short
  dead-inverter fault inside it is not reported. Fixing that is the job of the next
  playbook steps: drift monitoring (Evidently) and automatic retraining.
- **The replay does not retrain.** The replay model stays the one trained before the
  replay start, for the whole year. A monthly retrain inside the replay (on data up to
  the virtual today) would reduce the drift above; that is the "automated retraining"
  step.
- **Faults are injected into the expected-vs-actual table, not into the raw batch.**
  Simpler, and the detector only sees that table, but a fault never passes through the
  ingestion checks.
- **Two alert pages.** "Problems detected" still shows the Phase 4 batch alerts over
  the whole history; "Live monitoring" shows the replay's log. In production only the
  live one would remain.
- **The Live page refreshes on demand** (a Refresh button, and a 60 s cache), not by
  itself.
- **`serve` runs on this laptop.** If the process stops, the schedules stop. Docker and
  a cloud host are the next steps.
- **The flow test starts a temporary Prefect server**, which adds about a minute to the
  test suite.

## Interview questions

1. **Why an orchestrator, when `dvc repro` and a cron job would work?**
   Cron runs a command; it does not retry a failed step, show which step failed, keep a
   history of runs and their logs, or let someone rerun one day from a web page.
   Prefect does all that with two decorators. DVC still decides what is out of date.

2. **What is the replay simulator and why is it needed?**
   The data is historical, so there is no live feed. The replay feeds each site's last
   year back one day at a time behind a virtual clock, so daily monitoring runs exactly
   as it would in production, and its alerts can be checked against known injected
   faults.

3. **Where could leakage happen in this setup, and how did you prevent it?**
   The performance models were trained on all data, including the replay year. Using
   them in the replay would judge days they have already seen. The replay trains its
   own model on data ending before the replay start.

4. **How do you avoid alerting on the same problem every day?**
   An alert log with merge rules: the same site, direction and overlapping period is
   the same alert (its cause and size are updated); a detection older than 7 days is
   the moving window rediscovering the past, not news.

5. **What happens when one site's data is broken?**
   That site's ingest task fails after its retries, the site is marked failed in the
   day's summary and in the logs, and the other sites are still processed. The failure
   is visible in red in the Prefect UI.

## Try it yourself

Two terminals, from the repo root:

```powershell
uv run python -m prefect server start
```

```powershell
$env:PREFECT_API_URL = "http://127.0.0.1:4200/api"
uv run python scripts/run_replay.py start --inject
uv run python scripts/run_replay.py days 30
```

Open the dashboard's **Live monitoring** page to follow it as a client would, and
http://127.0.0.1:4200 for the engineering view: **Runs** shows each replay day as a run with its three
tasks per site, and **Artifacts → new-alerts** lists the alerts as they appeared. The
full log is `data/live/alerts.csv`. To run on the schedules instead, keep the server
running and start `uv run python scripts/serve_flows.py`.
