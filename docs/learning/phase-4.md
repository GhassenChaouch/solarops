# Phase 4: monitoring logic

## What was built

Everything in this phase reads one signal: **the performance ratio = measured power ÷
expected power**. "Expected" is the Phase 3 performance model's out-of-fold prediction.
A healthy system sits near 1, and each problem bends that ratio its own way.

| Module | What it does |
|---|---|
| `monitoring/signals.py` | Daily and hourly ratios, from hours with enough expected power (≥ 0.15 kW/kWp), on local days. Also flags clear days and reads daily rain and snow. |
| `monitoring/faults.py` | **Detector:** a "dead system" rule plus a two-sided CUSUM. **Cause** from the shape of the loss: dead inverter, partial loss, soiling, shading, snow, over-performance. **Injection** of synthetic faults for testing. |
| `monitoring/scoring.py` | Injects 25 faults of each kind at each of 4 sites, then scores recall, precision, delay, cause accuracy and false alarms. |
| `monitoring/soiling.py` | Soiling rate (% of output lost per dry day) from dry periods between washing rains, with a 90% interval. |
| `monitoring/cleaning.py` | A day-by-day soiling simulation, a rain-aware cleaning rule, a backtest of strategies, and `recommend()` for today's advice. |
| `monitoring/run.py` + `scripts/run_monitoring.py` | Writes everything to `data/processed/monitoring/`: alerts, scores, soiling, cleaning backtest, a visit-price sweep and today's plan. These are the hooks for `/alerts` and `/cleaning` in Phase 5. |
| `configs/monitoring.yaml` | All thresholds, plus prices (sourced, links in the comments) and the soiling assumption. |
| `notebooks/03_monitoring.ipynb` | Results; figures saved in `docs/figures/phase4/`. |

Run it with:

```
uv run python scripts/run_monitoring.py
```

It takes a few minutes and needs Phase 3's `models/` folder.

## Key decisions and why

**Detection runs on daily ratios, not hourly ones.** Hourly ratios are dominated by
cloud-timing errors. Summing a day's energy averages most of that out. Hourly detail is
still used, but only to recognize shading: a few hours of the day hit, the rest fine.

**Each site is compared with its own recent healthy level.** The reference is the median
of the last 60 days. The noise is a standard deviation computed after removing outliers.

- A first version used the MAD (median absolute deviation) alone. On 30–60 days it
  underestimated the noise by about 25%, and healthy synthetic data raised false
  alarms.
- Days inside an alert are left out of the reference, so a fault never becomes "the
  new normal".

**CUSUM for small persistent changes, with a minimum shift of 5%.** CUSUM adds up each
day's deviation beyond a slack. Noise cancels out, while a real shift keeps adding up
until it crosses the alarm level (8σ).

- The slack is at least half the smallest shift worth an alert. That's the classic
  CUSUM tuning.
- Without it, site 1423 got 36 alerts for 1–3% model drifts that nobody would send a
  technician for. With it, those disappeared.
- After a data gap longer than 7 days, CUSUM starts over. Without this, the start of
  1403's half-power fault was dated 8 months too early, across the gap, which made it
  look like gradual soiling.

**The cause comes from rules, not a classifier.** There are almost no labelled real
faults to train on, and rules are explainable to a technician:

| Cause | Rule |
|---|---|
| dead inverter | the ratio is near 0 |
| shading | some hours lose ≥ 25% while the median hour loses ≤ 8% |
| soiling | the first days' deficit is less than half of the last days' |
| partial loss | a drop that is none of the above |
| snow | any loss starting within 3 days after ≥ 1 cm of snowfall |
| over-performance | above expected: likely a sensor or data problem |

The cause is decided 7 days after the alert, which is what an operator would know by
then. Snow was added after the real data showed that **84 of 96** dead/partial alerts at
site 4 (Colorado) started just after snowfall.

**The detector is scored on injected faults.** That's the only way to get recall and
detection delay with known answers. Faults are injected into *healthy windows of real
data*, so the noise is realistic. The same windows without injection give the
false-alarm rate. Any real problems left inside those windows count as false alarms, so
the scores are pessimistic.

**Soiling uses the weather-only expectation, on clear days only.** A dusty site
pyranometer under-reads just like the panels do, so with it the soiling cancels out of
the ratio. On cloudy days the weather-only expectation is too noisy, so those days are
skipped.

**Clean when the soiling loss reaches L\* = √(2·C·r / (E·p)).** Here C is the visit
cost, r the soiling rate per day, E the daily energy and p the value of a kWh. If a
washing rain (≥ 5 mm) is forecast within 7 days, it waits instead, because rain is free.

- **Why this formula.** Cleaning every T days costs C/T per day in visits, plus on
  average E·p·r·T/2 per day in lost energy. The T that minimizes the sum is
  √(2C / (E·p·r)), and the loss reaches r·T = L\* at that point. It's the classic
  "economic order quantity" formula from inventory management.
- **When L\* is above the cap.** Soiling stops growing at 25%. If L\* is above that, a
  fully dirty panel costs less than any cleaning cycle, so the rule never cleans and
  waits for rain.
- **What went wrong first.** The first rule asked "does cleaning today, instead of
  never cleaning again, pay for the visit?". That ignores the option of cleaning
  *later*. With cheap visits it cleaned about 100 times a year in the desert and lost
  money against never cleaning. A sweep over visit prices exposed this.

**Prices come from public sources** (links in `configs/monitoring.yaml`):

| Input | Value | Source |
|---|---|---|
| Value of a kWh | **0.341 TND** | STEG residential low-voltage tariff, unchanged since May 2022 (bands of 176, 218, 341 and 414 millimes/kWh). A household that self-consumes solar avoids its top band; 301–500 kWh/month is typical. |
| Cleaning visit | **80 TND + 7 TND/kWp** (150 TND for 10 kWp) | Tunisian installers quote 200–600 DT per intervention, or about 200 DT for two cleanings a year on 5 kW. I took the low end, as for an installer cleaning its own customers. |
| Soiling rate | **0.3 %/day** (0.45 in Tozeur) | No Tunisian study found. Dry-period rates in semi-arid North Africa and Mediterranean sites are about 0.35–0.5 %/day (IEA PVPS Task 13). |

## Results

**Fault detection on injected faults** (400 faults per row, 4 sites):

| Fault | Recall | Median delay | Right cause | Recall | Median delay | Right cause |
|---|---|---|---|---|---|---|
| | *weather only* | | | *with site sensors* | | |
| Dead inverter | 0.84 | 0 d | 0.93 | 0.86 | 0 d | 0.90 |
| Partial loss (10–50%) | 0.85 | 3 d | 0.62 | 0.88 | 1 d | 0.86 |
| Soiling (0.2–1 %/day) | 0.87 | 13 d | 0.18 | 0.92 | 11 d | 0.55 |
| Shading (1–3 h) | 0.83 | 9 d | 0.36 | 0.72 | 2.5 d | 0.61 |
| **All** | **0.85** | 4 d | 0.52 | **0.85** | **1 d** | **0.73** |

| | Weather only | With site sensors |
|---|---|---|
| Precision | 0.51 | 0.68 |
| False alarms per site-year | 8.6 | 3.6 (1.2–2.7 at the PVDAQ sites, 8.2 at 2107) |

- **Recall is the same, everything else is better with sensors.** With the site's
  sensor, alerts come 3 days sooner on average, the cause is right much more often, and
  there are 2.4× fewer false alarms. Same lesson as Phase 3: a pyranometer on site is
  worth more than model tuning.
- **Dead inverters are missed about 14% of the time.** These are mostly dull winter days
  without enough usable hours.

**Real alerts:**
- **1403:** the 5-month half-power period (Oct 2018 to Mar 2019) is caught **the first
  day data returns**. It's labelled a partial loss at ratio 0.50, about 275 kWh/kWp lost.
  The "too high" winter of 2019–20 is flagged as over-performance, probably a sensor.
- **1423:** only over-performance alerts, almost every spring (ratio 1.06–1.56). A dusty
  or failing pyranometer in the windy season fits this, but it isn't verified.
- **Site 4:** 94 of 129 alerts are snow.
- **2107:** about 9 alerts a year, mostly unexplained partial losses. These are
  unverified: string trips or curtailment on an 893 kW plant would look exactly like
  this.

**Soiling** (% of output lost per dry day, weather-only expectation):

| Site | Rate | 90% interval | Note |
|---|---|---|---|
| 1423 | +0.014 | −0.020 to 0.024 | consistent with no soiling |
| 1418 | −0.011 | −0.027 to 0.020 | consistent with no soiling |
| 2107 | **+0.082** | 0.015 to 0.211 | +1.1% jump after rain: modest real soiling |
| 1403 | +0.14 | −0.05 to 0.46 | too noisy (humid Florida, short dry periods) |
| 4 | −0.135 | — | snow and melt, not meaningful |

**Validation:** soiling injected into 1423's real data at 0.1 and 0.3 %/day comes back
as **0.11** and **0.29**. So the method works, and the real sites simply have little
soiling. That matches Phase 1.

**Cleaning backtest** (a 10 kWp home, real 2017–2025 weather, 150 TND a visit), total
TND per year of cleaning plus lost energy:

| Site | Never clean | Every 30 days | Every 90 days | Rule | Rule + forecast |
|---|---|---|---|---|---|
| Bizerte | **423** | 1836 | 815 | 438 | 438 |
| Tunis | **475** | 1895 | 883 | 508 | 493 |
| Sfax | **739** | 1993 | 1065 | 811 | 778 |
| Gabès | 973 | 2050 | 1169 | 1015 | **952** |
| Tozeur | **1212** | 2178 | 1473 | 1212 | **1212** |

- **At the price of a professional visit, cleaning a home system barely pays.** The rule
  stays within about 40 TND/year of never cleaning, and only Gabès gains (+21
  TND/year).
- **Tozeur loses the most to dust, yet the rule never cleans there.** The panels re-soil
  so fast (0.45 %/day) that L\* lands above the 25% cap.
- **Fixed schedules lose 200–1,400 TND a year.**
- **The forecast always helps a little.** It skips visits that a rain a few days later
  would have made pointless.

**Visit-price sweep** (`cleaning_cost_sweep.csv`): what the rule with forecast saves
against never cleaning, in TND per year:

| Visit price | Bizerte | Tunis | Sfax | Gabès | Tozeur |
|---|---|---|---|---|---|
| 20 TND | 166 | 194 | 353 | 533 | **648** |
| 40 TND | 97 | 108 | 240 | 386 | 434 |
| 60 TND | 49 | 72 | 159 | 263 | 284 |
| 100 TND | 20 | 18 | 58 | 113 | 62 |
| 150 TND | −15 | −18 | −39 | 21 | 0 |

- **The visit price decides everything.** At 20–60 TND a visit (the owner cleaning, or
  an installer's marginal cost on a route of customers), cleaning pays everywhere, most
  in the dry south.
- **The business reading for the installer:** sell cleaning in the south as a cheap
  route service, not as single visits.
- **Why the rule loses a little at 150 TND:** L\* assumes no rain until the next
  cleaning. Rain sometimes washes the panels soon after a paid visit, and the 7-day
  forecast only catches part of that.

## Limitations and known issues

- **Prices are public estimates, not quotes.** The kWh value assumes a self-consuming
  household in the 301–500 kWh/month band. Net-metered surplus or a business on a
  medium-voltage tariff has a different value. The visit price is the least certain
  input, which is why the sweep exists.
- **The Tunisian soiling rate is an assumption from the literature,** not a
  measurement. With a real Tunisian system, `soiling.py` would measure it.
- **Real alerts can't be confirmed without maintenance logs.** That applies to 1423's
  spring over-performance and to 2107's partial losses.
- **Shading is the weakest cause:** 1–3 hours barely move the daily ratio. Hourly CUSUMs
  per hour of day would catch it sooner.
- **Soiling is often first labelled a partial loss.** At the alarm it has only grown for
  about 10 days, and a 7-day look can't always tell slow from sudden.
- **No real fault types beyond these six.** Inverter clipping changes, degradation
  trends and string-level faults (which need string data) aren't covered.
- **The simulated Tunisian production already includes 14% generic losses,** which
  contain some soiling. So the soiling loss is counted partly twice; it's small.
- **The cleaning backtest uses real future rain as a perfect forecast.** Real forecast
  errors would reduce the value of waiting for rain a little.

## Interview questions

1. **How do you evaluate a fault detector when you have almost no labelled faults?**
   - Inject synthetic faults with known start, size and type into healthy windows of real
     data, so the noise is realistic.
   - Measure recall, precision, detection delay and cause accuracy.
   - Run the same windows without injection to measure false alarms.
   - Then sanity-check on the few known real faults (1403's half-power period).
2. **Why CUSUM rather than a simple threshold?**
   - A fixed threshold only catches big drops, or raises constant alarms if set tight.
   - CUSUM accumulates small persistent deviations, so a 10% loss is caught in about a
     day while daily noise stays quiet.
   - The slack and the alarm level trade detection speed against false alarms. I set the
     slack from the smallest loss worth a site visit (5%).
3. **What went wrong first, and how did you fix it?**
   - The MAD underestimated the noise on short windows, causing false alarms, so I
     switched to a standard deviation after removing outliers.
   - Tiny model drifts raised alerts, so I added a minimum shift.
   - CUSUM bridged an 8-month data gap and misdated a fault, so it now resets after gaps.
   - Snow looked like dead inverters, so I added a snow cause from the weather data.
4. **Why estimate soiling with the weather-only model, not the site sensor?**
   - The pyranometer gets dusty too. The expected power then drops along with the actual
     power, and soiling disappears from the ratio.
   - The weather-only model doesn't see the dust, so the slide is visible. I use clear
     days only, to limit its noise.
5. **How do you decide when to clean?**
   - Clean when the loss reaches L\* = √(2·C·r / (E·p)), the economic order quantity:
     it minimizes visit cost plus lost energy per day. Never clean if L\* is above the
     maximum soiling.
   - Wait if washing rain is forecast within a week.
   - My first rule compared "clean now" with "never clean again" and over-cleaned. A
     sweep over visit prices exposed it.
   - Backtested on 9 years of real Tunisian weather with STEG prices: at 150 TND a
     visit, cleaning a home system barely pays. At 20–60 TND it saves 50–650 TND a
     year, most in the south.

## Try it yourself

1. In `configs/monitoring.yaml`, set `faults.min_shift` to `0.0`, then run:

   ```
   uv run python scripts/run_monitoring.py
   ```

   Compare the alert counts per site and the false alarms per year with the tables
   above. Why does a detector need a minimum effect size, not just statistical
   significance? Put it back to `0.05` afterwards.
2. In `configs/monitoring.yaml`, change `cleaning.tariff_tnd_per_kwh` to `0.414` (the
   top STEG band) and add `tozeur: 0.3` under `site_soiling_rate_pct_per_day`, then
   rerun. Why does Tozeur now get cleanings, even though dust builds up *more slowly*?
   Check your answer with the L\* formula.
