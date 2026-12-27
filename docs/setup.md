# Setup

How to run the project on your own machine and how to deploy it with your own accounts.

## Run it locally

Requires Docker and Python 3.12, 3.13 or 3.14. The pinned scikit-learn, NumPy and SciPy versions
do not support 3.11 or older, and dlt does not support 3.15 yet, so `pip install` fails there with
"No matching distribution found". CI and the Docker image use 3.12.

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

Or run everything in Docker, with no Python needed on your machine:

```bash
docker compose run --rm ingest   # create tables and load the last 7 days
docker compose up -d             # database, dashboard (localhost:8501) and API (localhost:8000/docs)
```

Load data by hand (safe to rerun, rows are upserted):

```bash
python -m pipeline.sources.digitraffic_trains                     # yesterday and today
python -m pipeline.sources.digitraffic_trains --date 2026-12-20   # a specific day
python -m pipeline.sources.fmi_weather --days-back 7              # weather for the last week
python -m ml.features --days-back 7                               # refresh the model's rows
python -m pipeline.storage                                        # how full the database is
```

Try the dlt version of the train loader (experiment, see the README):

```bash
python -m pipeline.dlt_trains --start 2026-12-20              # into dlt_trains.duckdb
python -m pipeline.dlt_trains --start 2026-12-20 --postgres   # into DATABASE_URL, schema dlt_trains
```

## Deploy (hosted database, scheduled loads, public dashboard)

These steps need your own accounts, so they are done by hand once:

1. **Database:** create a free PostgreSQL database (for example on [Neon](https://neon.tech) or
   [Supabase](https://supabase.com)) and copy its connection string.
2. **Secret:** in the GitHub repo go to *Settings > Secrets and variables > Actions > New repository secret*.
   Name it `DATABASE_URL` and paste the connection string.
3. **First load:** *Actions > ingest > Run workflow*, with `days_back` set to e.g. `14` to backfill two weeks.
4. **Hourly trigger:** GitHub's own `schedule` trigger turned out to be unreliable (in December 2026 it
   ran every 4 to 7 hours instead of every hour), so an external scheduler starts the load:
   - Create a fine-grained GitHub token with access to this repository only and the permission
     *Actions: Read and write*, expiring in one year (renew it before it runs out).
   - On [cron-job.org](https://cron-job.org) create a job: URL
     `https://api.github.com/repos/<owner>/<repo>/actions/workflows/ingest.yml/dispatches`, schedule
     `17 * * * *`, method POST, headers `Authorization: Bearer <token>`,
     `Accept: application/vnd.github+json`, `Content-Type: application/json`, body `{"ref":"main"}`.
     A test run should return 204.
   - Optionally a second job with `keep-dashboard-awake.yml` every 4 hours (`41 */4 * * *`).
   - GitHub's own schedule stays as a backup. The workflow's concurrency group stops two loads from
     running at the same time.
5. **Dashboard:** on [Streamlit Community Cloud](https://share.streamlit.io) create an app from the repo,
   branch `main`, file `dashboard/app.py`. Under *Advanced settings > Secrets* add
   `DATABASE_URL = "<the same connection string>"`.

GitHub pauses scheduled workflows (ingest, keep-dashboard-awake, retrain-check) in public repos after
60 days with no repository activity. Any commit resets the clock. If they do get paused, re-enable them
from the Actions tab.

## Project layout

| Path | What it is |
|---|---|
| `pipeline/` | Config, database access, run logging, storage check |
| `pipeline/sources/` | One module per data source (fetch, clean, upsert) |
| `db/migrations/` | Numbered SQL files, applied in order by `python -m pipeline.db` |
| `dashboard/` | Streamlit dashboard (`app.py`), its SQL (`queries.py`) and the prediction tab |
| `ml/` | Delay model: features and the `ml_arrivals` refresh, baseline, training, evaluation, prediction |
| `models/` | Trained model (`delay_model.joblib`) and its test metrics (`metrics.json`) |
| `api/` | FastAPI prediction service |
| `tests/` | pytest tests. Database tests run in a throwaway schema and skip if no database is available |
| `docker-compose.yml`, `Dockerfile` | Local PostgreSQL 16, dashboard, API and a one-off loader |
| `.github/workflows/` | `tests` (CI), `ingest` (load data), `keep-dashboard-awake`, `retrain-check` (monthly) |
| `scripts/wake_dashboard.py` | Headless-browser visit used by the keep-awake workflow |

## Database schema

- `train_stops`: one row per passenger train arrival or departure (scheduled vs actual time, delay).
  Deleted after 30 days (`TRAIN_STOPS_RETENTION_DAYS`), because one day is about 7 MB.
- `station_punctuality_daily`: arrivals, average delay and % on time per station and day, kept permanently.
  `daily_station_punctuality` is the view it is computed from.
- `weather_stations`, `weather_observations`: hourly FMI temperature, wind and precipitation (kept 30 days).
- `train_stations`: railway stations from Digitraffic, each linked to its nearest active weather station.
- `ml_arrivals`: the delay model's rows (features and label, one per arrival), kept permanently.
- `ingest_runs`: one row per pipeline run (status, row count, error), to spot failures.
- `series`, `observations`: a generic time-series layout from the first version, not used by the
  current sources.
