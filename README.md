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
| `ml/` | Delay model: features, baseline, training, prediction |
| `models/` | Trained model (`delay_model.joblib`) and its test metrics (`metrics.json`) |
| `api/` | FastAPI prediction service |
| `docker-compose.yml` | Local PostgreSQL 16, the dashboard, the API, and a one-off loader |
| `Dockerfile` | One image for the dashboard, API and loader |
| `.github/workflows/tests.yml` | CI that runs the tests against a real PostgreSQL |
| `.github/workflows/ingest.yml` | Hourly scheduled load into the hosted database |
| `.github/workflows/keep-dashboard-awake.yml` | Opens the live dashboard every 4 hours so it doesn't fall asleep; fails if the page shows an error |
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
first scheduled stop (from the timetable), and the weather in the last full hour that ended at
least an hour before arrival, at the nearest FMI station. It never sees actual times or delays of
the train it predicts. `tests/test_ml.py` checks both rules.

**Method:**
- **Baseline first:** the late rate for that station, hour and train category in the training
  period (smoothed toward the station's overall rate so rare combinations aren't 0% or 100%).
- **Model:** scikit-learn `HistGradientBoostingClassifier` on the features above.
- **Time-based split:** trained on 16 Nov to 12 Dec 2026 (401,611 arrivals), tested on the
  later days 13 to 21 Dec (132,752 arrivals, 9.3% late). No random split, because neighbouring
  arrivals are strongly related and a random split would leak the test days into training.

**Results on the test days** (from `models/metrics.json`):

| Method | ROC AUC ↑ | Average precision ↑ | Brier score ↓ |
|---|---|---|---|
| Model (timetable + weather) | 0.795 | 0.434 | 0.0682 |
| Same model without weather | 0.790 | 0.433 | 0.0681 |
| Baseline: historical late rate | 0.784 | 0.336 | 0.0729 |
| Always predict the average rate | 0.500 | 0.094 | 0.0850 |

**What this means, honestly:**
- The model only **slightly** beats the baseline at ranking arrivals by risk (ROC AUC 0.795 vs
  0.784). Most of the signal is "which station, line and time of day", which the baseline
  already captures.
- It is **clearly better at picking out the arrivals that do end up late** (average precision
  0.43 vs 0.34) and its probabilities are a bit more accurate (lower Brier score).
- **Weather adds almost nothing** in this period: removing it changes ROC AUC by 0.005. The
  five weeks may simply not include enough unusual weather, and nearest-station weather is a rough
  proxy for conditions along a whole route. More data, including heavy snow, would be the honest test.
- The most useful features by permutation importance are commuter line, station, minutes into
  the trip and hour of day.

**Use it:**

```bash
python -m ml.train --start 2026-11-16 --end 2026-12-21   # retrain from the database
uvicorn api.main:app --reload                            # API docs at http://localhost:8000/docs
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' -d '{"station": "TPE",
  "scheduled_arrival": "2026-12-22T17:45:00+02:00", "train_category": "Long-distance",
  "train_type": "IC", "trip_minutes": 95}'
```

The API looks up the weather from the database when `DATABASE_URL` is set, or takes it in the
request. The dashboard's **Delay prediction** tab uses the same model file.

The committed model was trained on a local database backfilled with 36 days of data
(the hosted database keeps only 30 days of raw rows).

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

Note: GitHub pauses scheduled workflows in public repos after 60 days with no repository activity.
Re-enable it from the Actions tab if that happens.

## Roadmap

- [x] Project skeleton, local database, schema, migrations, CI
- [x] Digitraffic train punctuality ingest (fetch, clean, upsert) with tests
- [x] Scheduled GitHub Actions job writing to hosted PostgreSQL
- [x] Streamlit dashboard
- [x] Add a second source (FMI weather) and combine it with the first
- [x] Delay prediction model with a baseline, served by an API and a dashboard tab
- [ ] Retrain on a longer period (including heavy snow) and check whether weather starts to matter
- [ ] Use real-time position of the train (delay at earlier stops) for short-horizon predictions
