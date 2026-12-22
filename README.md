# Data-Pipelining

An end-to-end data pipeline with a dashboard: pull Finnish open data on a schedule,
clean it, store it in PostgreSQL, and show it in a Streamlit dashboard.

![Dashboard showing daily on-time percentage for commuter and long-distance trains and the least punctual stations](docs/dashboard.png)

**Live dashboard:** https://finnish-train-punctuality.streamlit.app/ (Finnish passenger train punctuality).
It runs on Streamlit's free tier, so if it has been idle it may show a "wake up" screen first; click the button and it loads in under a minute.

![tests](https://github.com/khanhhungdoan/Data-Pipelining/actions/workflows/tests.yml/badge.svg)
![ingest](https://github.com/khanhhungdoan/Data-Pipelining/actions/workflows/ingest.yml/badge.svg)

## Architecture

```
Finnish open data APIs ──> Python ingest job ──> PostgreSQL ──> Streamlit dashboard
 (FMI, Digitraffic, ...)   (GitHub Actions, cron)   (hosted)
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
| `dashboard/` | Streamlit dashboard (`app.py`) and its SQL (`queries.py`) |
| `docker-compose.yml` | Local PostgreSQL 16, the dashboard, and a one-off loader |
| `Dockerfile` | Image for the dashboard and loader |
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

## Data sources

| Source | Module | Key needed? |
|---|---|---|
| [Digitraffic rail](https://www.digitraffic.fi/en/railway-traffic/): passenger train punctuality | `pipeline/sources/digitraffic_trains.py` | No |

Load yesterday and today (safe to rerun, rows are upserted):

```bash
python -m pipeline.sources.digitraffic_trains
python -m pipeline.sources.digitraffic_trains --date 2026-12-20   # a specific day
```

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
docker compose up -d             # database + dashboard at http://localhost:8501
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
- [ ] Add a second source (e.g. Digitraffic) and combine it with the first
