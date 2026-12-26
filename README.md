# Data-Pipelining

An end-to-end data pipeline with a dashboard. Every hour it pulls Finnish open data (train
punctuality and weather), cleans it, stores it in PostgreSQL and shows it in a Streamlit dashboard.
On top of it, a model predicts whether a train will arrive 3 or more minutes late, served by a
FastAPI endpoint and a dashboard tab.

I chose live Finnish open data instead of a Kaggle dataset because a static CSV does not need a
pipeline. This data changes every hour, so I had to deal with scheduling, reruns, missing hours and
a small free database, which is closer to what real data work looks like.

![Dashboard showing daily on-time percentage for commuter and long-distance trains and the least punctual stations](docs/dashboard.png)

**Live dashboard:** https://finnish-train-punctuality.streamlit.app/
It runs on Streamlit's free tier, so if nobody has opened it for a while it may show a "wake up"
screen first. Click the button and it loads in under a minute.

![tests](https://github.com/khanhhungdoan/Data-Pipelining/actions/workflows/tests.yml/badge.svg)
![ingest](https://github.com/khanhhungdoan/Data-Pipelining/actions/workflows/ingest.yml/badge.svg)

## How it works

```
Digitraffic (trains) ─┐                                       ┌─> Streamlit dashboard
                      ├─> Python ingest job ──> PostgreSQL ──┤     (punctuality + prediction tab)
FMI (weather) ────────┘   (GitHub Actions)       (Neon)       ├─> ml/train.py ──> models/delay_model.joblib
                                                              └─> FastAPI /predict (Docker)
```

| Source | What it gives | Key needed? |
|---|---|---|
| [Digitraffic rail](https://www.digitraffic.fi/en/railway-traffic/) | Scheduled and actual times of every passenger train stop, plus station locations | No |
| [FMI open data](https://en.ilmatieteenlaitos.fi/open-data) | Hourly temperature, wind and precipitation from weather stations | No |

- A GitHub Actions workflow loads yesterday and today into a hosted PostgreSQL database (Neon)
  every hour. GitHub's own scheduler skipped many hours, so an external scheduler (cron-job.org)
  starts it through the GitHub API, with GitHub's schedule kept as a backup.
  Loads are upserts, so running a load twice never creates duplicates, and every run is logged.
- Raw train stops and weather are deleted after 30 days to fit in the free database. Daily
  punctuality per station and the model's training rows are kept permanently.
- The same code runs locally against PostgreSQL in Docker. Tests run in CI against a real database,
  including a test that runs the whole dashboard script.
- "On time" here means arriving less than 3 minutes late. This is my own rule for the project, not
  the official definition.

Setup, deployment, project layout and the database schema are in [docs/setup.md](docs/setup.md).

## Delay prediction

**Question:** will a passenger train arrive at a station 3 or more minutes late?

**How I tested it:**
- The model only gets what is known **one hour before the scheduled arrival**: station, train type,
  commuter line, hour, weekday, minutes since the train's first stop, and the latest weather near
  the station. It never sees how the train is actually running.
- I built a **baseline first**: the historical late rate for that station, hour and train category.
  The model has to beat this to be worth anything.
- The data is **split by time**: trained on 16 Nov to 12 Dec 2026, tested on the later days 13 to
  21 Dec. A random split would leak the test days into training.
- Results are shown **per train category**, because long-distance trains are late much more often
  than commuter trains, and mixing them makes both the model and the baseline look better.
- The ranges in brackets are **95% bootstrap intervals** that resample whole train runs.

| Trains | Test arrivals | Late | Avg. precision model | baseline | difference (95% interval) | ROC AUC model | baseline | difference (95% interval) |
|---|---|---|---|---|---|---|---|---|
| Commuter | 117,656 | 7.3% | 0.402 | 0.288 | +0.114 (+0.099 to +0.129) | 0.765 | 0.755 | +0.010 (−0.005 to +0.025) |
| Long-distance | 15,078 | 25.2% | 0.431 | 0.403 | +0.028 (+0.015 to +0.042) | 0.697 | 0.672 | +0.026 (+0.016 to +0.036) |

Average precision measures how well the model finds the arrivals that do end up late (a random
guess scores the late rate, e.g. 0.073 for commuter trains). ROC AUC measures how well it ranks all
arrivals from least to most risky (0.5 is random).

**What this means:** for commuter trains, which are 89% of arrivals, the model is clearly better at
finding the late arrivals, but its overall ranking is not reliably better than the baseline. For
long-distance trains it is reliably better, but both are weak. From the timetable alone, a
long-distance train's delay is hard to predict.

More details (the exact leakage rules, the API, retraining and the storage limit) are in
[docs/model.md](docs/model.md).

## What surprised me

1. **The weather added almost nothing.** I expected weather to be one of the strongest features in
   a Finnish winter. In practice, removing all weather features changed ROC AUC by about +0.005 for
   commuter trains and −0.007 for long-distance trains, which is the same size as the noise between
   training runs. My guess is that five weeks did not include enough heavy snow, and that the
   weather at the nearest station says little about a whole route.
2. **A feature that looked harmful was actually useful.** Precipitation had a negative permutation
   importance, so I removed it and retrained. The model got worse in 3 out of 3 runs with different
   random seeds. I learned that permutation importance describes one trained model, not what
   happens when you train again without that feature.
3. **For most trains, the model is not reliably better than a simple historical rate at ranking.**
   For commuter trains the confidence interval of the ROC AUC difference crosses zero. Where the
   model does clearly win is average precision, which is closer to what it is for: finding the
   arrivals that will actually be late.

## Experiment: the same loader with dlt

To see what a data loading library would change, I rebuilt the train loader with
[dlt](https://dlthub.com) in `pipeline/dlt_trains.py`, next to the original one. It loads the same
API into DuckDB or PostgreSQL. For 20 December 2026 both versions give exactly the same result:
26,630 stops, 13,153 measured arrivals, 95.0% on time. Running it twice for the same day does not
double any rows (`tests/test_dlt_trains.py`).

| | My loader | dlt version |
|---|---|---|
| Lines of code | 177 lines plus 38 lines of SQL for the table | 81 lines (it reuses my fetch function) |
| Table creation | I write the SQL migration | dlt creates the tables, plus a child table for the nested stops |
| No duplicates on rerun | My own `ON CONFLICT` upsert | `write_disposition="merge"` with a primary key |
| Only new days | Always loads yesterday and today | Incremental loading remembers the last loaded day |
| New field in the API | Ignored until I change the code and the table | A new column appears by itself |
| Data cleaning | Done in Python before loading | Raw data is loaded; the delay rules become SQL on top |

**What was easier with dlt:** no SQL for tables or upserts, the nested stop rows are handled for
me, and a new API field does not break anything. **What was harder:** I had to learn how dlt
names columns, guesses types and keeps state between runs, and connecting to my local Postgres
failed until I added a password. The main loader also refreshes daily totals, deletes old rows
and logs every run, which the dlt version does not do yet, so it stays the one in production.
Every problem I hit is in [docs/dlt-friction-log.md](docs/dlt-friction-log.md).

## Known limits

- **Storage:** the model's training rows are kept forever and grow about 68 MB a month, so the free
  database will be full around September 2027. Every load prints how full the database is and
  warns from 80%. ([#11](https://github.com/khanhhungdoan/Data-Pipelining/issues/11))
- **Short period:** the model has only seen five weeks of data, with no real snowstorm.
  ([#13](https://github.com/khanhhungdoan/Data-Pipelining/issues/13))
- **Short horizon:** the API only predicts up to a few hours past the newest loaded weather, and it
  returns an error instead of guessing when weather is missing.

## Roadmap

- [x] Project skeleton, local database, migrations, CI
- [x] Digitraffic train punctuality ingest with tests
- [x] Scheduled loads into a hosted PostgreSQL
- [x] Streamlit dashboard
- [x] Second source (FMI weather) joined to the trains
- [x] Delay prediction model with a baseline, an API and a dashboard tab
- [x] Permanent training rows and a monthly retrain check
- [ ] Retrain once the data covers a snowy period ([#13](https://github.com/khanhhungdoan/Data-Pipelining/issues/13))
- [ ] Add real-time train positions as a new data source ([#12](https://github.com/khanhhungdoan/Data-Pipelining/issues/12))
- [ ] Keep the database under its storage limit ([#11](https://github.com/khanhhungdoan/Data-Pipelining/issues/11))
