# Data-Pipelining

An end-to-end data pipeline with a dashboard: pull Finnish open data on a schedule,
clean it, store it in PostgreSQL, and show it in a Streamlit dashboard.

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
| `tests/` | pytest tests. Database tests run in a throwaway schema and skip if no DB is available |
| `docker-compose.yml` | Local PostgreSQL 16 |
| `.github/workflows/` | CI that runs the tests against a real PostgreSQL |

## Database schema

- `series`: one row per tracked dataset (source, id, name, unit).
- `observations`: the time series values. The primary key `(source, series_id, start_time)`
  lets the ingest job upsert, so re-running a load never creates duplicates.
- `ingest_runs`: one row per pipeline run (status, row count, error), to spot failures.
- `train_stops`: one row per passenger train arrival or departure (scheduled vs actual time, delay).
- `daily_station_punctuality` (view): arrivals, average delay and % on time per station and day.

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

## Roadmap

- [x] Project skeleton, local database, schema, migrations, CI
- [x] Digitraffic train punctuality ingest (fetch, clean, upsert) with tests
- [ ] Scheduled GitHub Actions job writing to hosted PostgreSQL
- [ ] Streamlit dashboard
- [ ] Add a second source (e.g. Digitraffic) and combine it with the first
