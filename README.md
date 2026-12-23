# Data-Pipelining

An end-to-end data pipeline with a dashboard: pull Finnish open data on a schedule,
clean it, store it in PostgreSQL, and show it in a Streamlit dashboard. On top of it, a
model predicts whether a train will arrive 3+ minutes late, served by a FastAPI endpoint
and a dashboard tab.

![Dashboard showing daily on-time percentage for commuter and long-distance trains and the least punctual stations](docs/dashboard.png)

**Live dashboard:** https://finnish-train-punctuality.streamlit.app/ (Finnish passenger train punctuality).
It runs on Streamlit's free tier, so if it has been idle it may show a "wake up" screen first; click the button and it loads in under a minute.

![tests](https://github.com/khanhhungdoan/Data-Pipelining/actions/workflows/tests.yml/badge.svg)
![ingest](https://github.com/khanhhungdoan/Data-Pipelining/actions/workflows/ingest.yml/badge.svg)

## Architecture

```
Digitraffic (trains) ─┐                                       ┌─> Streamlit dashboard
                      ├─> Python ingest job ──> PostgreSQL ──┤     (punctuality + prediction tab)
FMI (weather) ────────┘   (GitHub Actions)       (hosted)     ├─> ml/train.py ──> models/delay_model.joblib
                                                              └─> FastAPI /predict (Docker)
```

- **Production:** a scheduled GitHub Actions job writes to a hosted PostgreSQL
  (for example Neon or Supabase). The connection string is the `DATABASE_URL` repository secret.
- **Local development:** the same code runs against PostgreSQL in Docker.

## Project layout

| Path | What it is |
|---|---|
| `pipeline/` | Python package: config, database access, run logging |
| `pipeline/sources/` | One module per data source (fetch, clean, upsert) |
| `db/migrations/` | Numbered SQL files, applied in order by `python -m pipeline.db` |
| `tests/` | pytest tests. Database tests run in a throwaway schema and skip if no DB is available. `test_dashboard_app.py` runs the real dashboard script against a real database |
| `dashboard/` | Streamlit dashboard (`app.py`), its SQL (`queries.py`) and the prediction tab |
| `ml/` | Delay model: features (and the `ml_arrivals` refresh), baseline, training, evaluation with bootstrap intervals, prediction |
| `models/` | Trained model (`delay_model.joblib`) and its test metrics (`metrics.json`) |
| `api/` | FastAPI prediction service |
| `docker-compose.yml` | Local PostgreSQL 16, the dashboard, the API, and a one-off loader |
| `Dockerfile` | One image for the dashboard, API and loader |
| `.github/workflows/tests.yml` | CI that runs the tests against a real PostgreSQL |
| `.github/workflows/ingest.yml` | Hourly scheduled load into the hosted database |
| `.github/workflows/keep-dashboard-awake.yml` | Opens the live dashboard every 4 hours so it doesn't fall asleep; fails if the page shows an error |
| `.github/workflows/retrain-check.yml` | Monthly retrain on all kept data; fails if the model doesn't beat the baseline |
| `scripts/wake_dashboard.py` | Headless-browser visit used by that workflow |

## Database schema

- `series`: one row per tracked dataset (source, id, name, unit).
- `observations`: the time series values. The primary key `(source, series_id, start_time)`
  lets the ingest job upsert, so re-running a load never creates duplicates.
- `ingest_runs`: one row per pipeline run (status, row count, error), to spot failures.
- `train_stops`: one row per passenger train arrival or departure (scheduled vs actual time, delay).
- `daily_station_punctuality` (view): arrivals, average delay and % on time per station and day.
- `station_punctuality_daily`: the same numbers stored permanently. Raw `train_stops` are deleted after
  30 days (`TRAIN_STOPS_RETENTION_DAYS`) because one day is ~7 MB and free hosted tiers are small.
- `weather_stations`, `weather_observations`: hourly FMI temperature, wind and precipitation (kept 30 days).
- `train_stations`: railway stations from Digitraffic, each linked to its nearest active weather station.
- `ml_arrivals`: the delay model's rows (features and label, one per arrival), kept permanently so the
  model can be retrained on more than 30 days.

## Data sources

| Source | Module | Key needed? |
|---|---|---|
| [Digitraffic rail](https://www.digitraffic.fi/en/railway-traffic/): passenger train punctuality | `pipeline/sources/digitraffic_trains.py` | No |
| [FMI open data](https://en.ilmatieteenlaitos.fi/open-data): hourly weather observations, plus Digitraffic station locations | `pipeline/sources/fmi_weather.py` | No |

Load yesterday and today (safe to rerun, rows are upserted):

```bash
python -m pipeline.sources.digitraffic_trains
python -m pipeline.sources.digitraffic_trains --date 2026-12-20   # a specific day
python -m pipeline.sources.fmi_weather --days-back 7              # weather for the last week
```

## Delay prediction

**Question:** will a passenger train arrive at a station 3 or more minutes late (the same
"on time" rule the dashboard uses)?

**Rule against leakage:** the model only gets what is known **one hour before the scheduled
arrival**: station, train type and commuter line, hour and weekday, minutes since the train's
first scheduled stop (from the timetable), and the latest hourly weather observation that ended at
least an hour before arrival (at most 6 hours older than that) at the nearest FMI station.
Training and the API use exactly the same weather rule. The model never sees actual times or
delays of the train it predicts. `tests/test_ml.py` checks these rules.

**Method:**
- **Baseline first:** the late rate for that station, hour and train category in the training
  period (smoothed toward the station's overall rate so rare combinations aren't 0% or 100%).
- **Model:** scikit-learn `HistGradientBoostingClassifier` on the features above.
- **Time-based split:** trained on 16 Nov to 12 Dec 2026 (401,332 arrivals, 7.8% late), tested
  on the later days 13 to 21 Dec (132,734 arrivals, 9.3% late). No random split, because
  neighbouring arrivals are strongly related and a random split would leak the test days into training.
- **Uncertainty:** 95% intervals from a bootstrap (2,000 draws) that resamples whole train runs
  (all stops of one train on one day), because one delay carries on to the next stops of the same
  train. With 2,000 draws the interval ends move by about ±0.001 between bootstrap runs, so they are
  quoted to 3 decimals and no more.
- **Data used:** arrivals without a weather observation in the 6-hour window are left out, because
  the API refuses to predict without weather. That was 297 of 534,363 arrivals (0.06%): all 72
  arrivals at Haparanda (HPA, in Sweden, which has no FMI station mapping) and a few hours of missing
  FMI data spread over many stations.

**Results on the test days, per train category** (from `models/metrics.json`). Results are split
by category because the overall score is flattered by the mix: long-distance trains are late
much more often than commuter trains, and both the model and the baseline get that for free.

| Trains | Test arrivals | Late | Avg. precision model | baseline | difference (95% interval) | ROC AUC model | baseline | difference (95% interval) |
|---|---|---|---|---|---|---|---|---|
| Commuter | 117,656 | 7.3% | 0.402 | 0.288 | +0.114 (+0.099 to +0.129) | 0.765 | 0.755 | +0.010 (−0.005 to +0.025) |
| Long-distance | 15,078 | 25.2% | 0.431 | 0.403 | +0.028 (+0.015 to +0.042) | 0.697 | 0.672 | +0.026 (+0.016 to +0.036) |

Average precision measures how well the arrivals that do end up late are found among the ones the
model flags as risky (a random guess scores the late rate, e.g. 0.073 for commuter trains). ROC AUC
measures how well all arrivals are ranked from least to most risky (0.5 = random).

**What this means, honestly:**
- For **commuter trains** (89% of arrivals) the model is clearly better at **picking out the
  arrivals that do end up late** (average precision 0.40 vs 0.29, far outside the noise). Its
  overall ranking is only a little better and that interval includes zero, so that part isn't reliable.
- For **long-distance trains** the model is reliably better than the baseline, but both are weak
  (ROC AUC around 0.7): from the timetable alone, a long-distance train's delay is hard to predict.
- **Weather barely matters in this period, and not in a consistent direction.** Over 3 training
  runs with different random seeds, removing all weather changed ROC AUC by about +0.005 for
  commuter trains and −0.007 for long-distance trains. The five weeks may simply not include
  enough unusual weather, and nearest-station weather is a rough proxy for a whole route.
- **Precipitation stays in.** It had a slightly negative permutation importance, so I retrained
  without it: that was worse in 3 out of 3 seeds (overall ROC AUC 0.776 to 0.787 instead of 0.792 to 0.795).
  Permutation importance describes one fitted model, not what happens when you refit without a feature.
- Differences of about 0.005 between training runs are normal noise here, so small gaps in the
  table should not be over-read.
- The most useful features by permutation importance are commuter line, station, minutes into
  the trip and hour of day.

**API input contract:** every input the model was trained with is required. A commuter train must
have a commuter line and a long-distance train must not; `trip_minutes` is required; weather either
comes in the request (temperature and wind; precipitation may be null, as for stations that don't
measure it) or is looked up in the database. If no weather observation exists within the window,
the API returns an error instead of guessing, which also means it only predicts up to a few hours
past the newest loaded weather.

**Data kept for retraining:** raw train stops are deleted after 30 days to stay inside the free
database. Each ingest run therefore also writes the model's rows (features and label only) to a
permanent `ml_arrivals` table. Training reads from that table and stops with an error if you ask
for a start date older than the data it has, instead of quietly training on less. On the hosted
database that table starts on **22 November 2026** (it was filled from the 30 days of raw data
still there), so `--start 2026-11-16`, the committed model's period, only works on a local
database backfilled further; use `--all-available` on the hosted one.

**Monthly retrain check:** the `retrain-check` workflow retrains on everything in `ml_arrivals` and
fails if, in any train category, average precision is not clearly better than the baseline (the
lower end of its interval must be above zero) or ROC AUC is clearly worse (the upper end below
zero). It decides on intervals, not on the point estimates, so noise alone doesn't make it pass
or fail. It does not replace the committed model by itself.

**Storage limit:** `ml_arrivals` grows forever, so the free database will eventually fill up, and
then the hourly load starts failing. Measured on the hosted database on 23 December 2026: 380 MB used
of Neon's 1 GB free limit (raw train stops 267 MB, which stays level because of the 30-day prune;
`ml_arrivals` 73 MB, growing about 68 MB a month). At that rate the database is **full around
September 2027**. Every ingest run prints how full it is (`python -m pipeline.storage`) and shows a
warning from 80% (around July 2027). Ways to buy time, cheapest first:
- keep raw train stops for 14 days instead of 30 (`TRAIN_STOPS_RETENTION_DAYS`), which frees about
  140 MB (Postgres only hands deleted space to other tables after a one-off `VACUUM FULL train_stops`);
- after 24 months, aggregate old `ml_arrivals` rows or move them to a file.
Replacing the text columns with small lookup keys was tested and saves only about 12%, because
most of each row is Postgres's fixed row overhead and the primary-key index, so it wasn't done.

**Use it:**

```bash
python -m ml.features --days-back 30                     # fill the ml_arrivals table
python -m ml.train --all-available --check              # retrain on everything kept, gate as in CI
python -m ml.train --start 2026-11-16 --end 2026-12-21   # the committed model's period (needs local data from 16 Nov)
uvicorn api.main:app --reload                            # API docs at http://localhost:8000/docs
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' -d '{"station": "TPE",
  "scheduled_arrival": "2026-12-22T17:45:00+02:00", "train_category": "Long-distance",
  "train_type": "IC", "trip_minutes": 95, "temperature_c": -8, "wind_speed_ms": 4}'
```

The dashboard's **Delay prediction** tab uses the same model file and the same rules.
The committed model was trained on a local database backfilled with 36 days of data. Training
is reproducible: the same data and seed give the same model and the same numbers.

## Run it locally

Requires Docker and Python 3.11+.

```bash
cp .env.example .env              # local settings (never commit .env)
docker compose up -d --wait       # start PostgreSQL
python -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python -m pipeline.db             # create the tables
python -m pytest                  # run the tests
```

Stop the database with `docker compose down` (add `-v` to delete its data too).

Or run everything in Docker, no Python needed on your machine:

```bash
docker compose run --rm ingest   # create tables and load the last 7 days
docker compose up -d             # database, dashboard (localhost:8501) and API (localhost:8000/docs)
```

## Deploy (hosted database + scheduled loads + public dashboard)

These steps need your own accounts, so they are done by hand once:

1. **Database:** create a free PostgreSQL database (for example on [Neon](https://neon.tech) or
   [Supabase](https://supabase.com)) and copy its connection string.
2. **Secret:** in this GitHub repo go to *Settings > Secrets and variables > Actions > New repository secret*.
   Name it `DATABASE_URL` and paste the connection string.
3. **First load:** *Actions > ingest > Run workflow*, with `days_back` set to e.g. `14` to backfill two weeks.
   After that the workflow runs every hour by itself.
4. **Dashboard:** on [Streamlit Community Cloud](https://share.streamlit.io) create an app from this repo,
   branch `main`, file `dashboard/app.py`. Under *Advanced settings > Secrets* add
   `DATABASE_URL = "<the same connection string>"`.

Note: GitHub pauses scheduled workflows (ingest, keep-dashboard-awake, retrain-check) in public
repos after 60 days with no repository activity. Any commit resets the clock; if they do get
paused, re-enable them from the Actions tab.

## Roadmap

- [x] Project skeleton, local database, schema, migrations, CI
- [x] Digitraffic train punctuality ingest (fetch, clean, upsert) with tests
- [x] Scheduled GitHub Actions job writing to hosted PostgreSQL
- [x] Streamlit dashboard
- [x] Add a second source (FMI weather) and combine it with the first
- [x] Delay prediction model with a baseline, served by an API and a dashboard tab
- [x] Keep the model's training rows permanently, with a monthly retrain check
- [ ] Retrain on a longer period (including heavy snow) and check whether weather starts to matter
- [ ] Use real-time position of the train (delay at earlier stops) for short-horizon predictions
