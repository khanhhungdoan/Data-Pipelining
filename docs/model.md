# Delay model: details

The short version is in the [README](../README.md). This page has the details behind it.

## Rules

- **Target:** the train arrives at a station 3 or more minutes late (the dashboard's "on time" rule).
- **No leakage:** the model only gets what is known one hour before the scheduled arrival: station,
  train type and commuter line, hour and weekday, minutes since the train's first scheduled stop, and
  the latest hourly weather observation that ended at least an hour before arrival (at most 6 hours
  older than that) at the nearest FMI station. Training and the API use exactly the same weather rule.
  It never sees actual times or delays of the train it predicts. `tests/test_ml.py` checks these rules.
- **Baseline:** the late rate for that station, hour and train category in the training period,
  smoothed toward the station's overall rate so rare combinations are not 0% or 100%.
- **Model:** scikit-learn `HistGradientBoostingClassifier`. Training is reproducible: the same data
  and seed give the same model.
- **Split by time:** trained on 16 Nov to 12 Dec 2026 (401,332 arrivals, 7.8% late), tested on 13 to
  21 Dec (132,734 arrivals, 9.3% late). A random split would leak the test days into training,
  because arrivals close in time are strongly related.
- **Intervals:** 95% bootstrap intervals (2,000 draws) that resample whole train runs, because one
  delay carries on to the next stops of the same train. The interval ends move by about ±0.001
  between bootstrap runs, so they are quoted to 3 decimals.
- **Rows without weather** are left out, because the API refuses to predict without weather: 297 of
  534,363 arrivals (0.06%). 72 of them are all the arrivals at Haparanda (in Sweden, no FMI mapping).

## Results

All numbers are in `models/metrics.json`, including Brier score, log loss, the ablations and
permutation importance. The most useful features are commuter line, station, minutes into the trip
and hour of day. Removing all weather changed ROC AUC by about +0.005 for commuter trains and
−0.007 for long-distance trains (3 random seeds). Removing only precipitation lowered overall
ROC AUC from 0.792 to 0.795 down to 0.776 to 0.787 (3 seeds), so it stays in.

The committed model was trained on a local database backfilled with 36 days. On the hosted database
`ml_arrivals` starts on 22 November 2026, so use `--all-available` there; `--start 2026-11-16` stops
with an error, on purpose, instead of quietly training on less data.

## API

```bash
uvicorn api.main:app --reload       # docs at http://localhost:8000/docs
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' -d '{"station": "TPE",
  "scheduled_arrival": "2026-12-22T17:45:00+02:00", "train_category": "Long-distance",
  "train_type": "IC", "trip_minutes": 95, "temperature_c": -8, "wind_speed_ms": 4}'
```

Every input the model was trained with is required. A commuter train must have a commuter line and a
long-distance train must not. Weather comes in the request (temperature and wind; precipitation may be
null, as for stations that do not measure it) or is looked up in the database. If there is no weather
observation in the window, the API returns an error instead of guessing, so it only predicts up to a
few hours past the newest loaded weather. The API keeps a small database connection pool.

## Retraining

```bash
python -m ml.features --days-back 30           # fill ml_arrivals from the raw tables
python -m ml.train --all-available --check     # retrain on everything kept, with the same gate as CI
```

The monthly `retrain-check` workflow runs the second command. It fails if, in any train category,
average precision is not clearly better than the baseline (lower end of its interval above zero) or
ROC AUC is clearly worse (upper end below zero). It decides on intervals, not single numbers, so
noise alone does not make it pass or fail. It uploads the new model as an artifact and does not
replace the committed one by itself.

## Storage limit

Raw train stops are deleted after 30 days, but `ml_arrivals` is kept forever. Measured on the hosted
database on 23 December 2026: 380 MB of Neon's 1 GB free limit (raw train stops 267 MB, staying level;
`ml_arrivals` 73 MB, growing about 68 MB a month). At that rate the database is full around
September 2027, and then the hourly load would start failing. Every ingest run prints how full the
database is and shows a warning from 80% (around July 2027). Ways to buy time, cheapest first:

- keep raw train stops for 14 days instead of 30 (`TRAIN_STOPS_RETENTION_DAYS`), about 140 MB
  (Postgres only gives deleted space to other tables after a one-off `VACUUM FULL train_stops`);
- after 24 months, aggregate old `ml_arrivals` rows or move them to a file.

Replacing the text columns with small lookup keys was tested and saved only about 12%, because most
of each row is Postgres's fixed row overhead and the primary-key index.
