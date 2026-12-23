"""Build the training / prediction rows.

Leakage rule: every feature must be known ONE HOUR BEFORE the scheduled arrival.
- Timetable facts (station, train type, scheduled times) are known in advance.
- Weather: the latest hourly FMI observation that ended at least one hour before
  the arrival, and at most WEATHER_MAX_AGE_HOURS older than that. Training and
  serving use exactly this rule (see ml.predict.lookup_weather).
- Nothing about how this train is actually running (actual times, delays at
  earlier stops) is used: that would be strong but it's the thing we predict.

Rows are stored permanently in ml_arrivals (raw train_stops are pruned after
30 days), so training can use more history than the raw table keeps.
"""

from datetime import date, timedelta

import pandas as pd

LATE_THRESHOLD_MIN = 3  # same rule as the dashboard: on time = under 3 minutes late
WEATHER_MAX_AGE_HOURS = 6
CATEGORICAL = ["station", "train_category", "train_type", "commuter_line"]
# precip_mm had a slightly negative permutation importance in the first model, so
# dropping it was tested (models/metrics.json, ablations.without_precipitation).
# Refitting without it was worse for 3 out of 3 random seeds, so it stays.
NUMERIC = ["hour", "weekday", "trip_minutes", "temperature_c", "wind_speed_ms", "precip_mm"]
FEATURES = CATEGORICAL + NUMERIC
WEATHER = ["temperature_c", "wind_speed_ms", "precip_mm"]

# Computes ml_arrivals rows from train_stops + weather for a range of departure dates.
REFRESH_SQL = f"""
INSERT INTO ml_arrivals (
    departure_date, train_number, station, scheduled_time, train_category, train_type,
    commuter_line, hour, weekday, trip_minutes, weather_obs_time,
    temperature_c, wind_speed_ms, precip_mm, late)
WITH stops AS (
    SELECT s.*,
           -- minutes since the train's first scheduled stop: known from the timetable
           extract(epoch FROM s.scheduled_time - min(s.scheduled_time) OVER (
               PARTITION BY s.departure_date, s.train_number)) / 60.0 AS trip_minutes
    FROM train_stops s
    WHERE s.departure_date BETWEEN %(start)s AND %(end)s
)
SELECT
    a.departure_date, a.train_number, a.station, a.scheduled_time,
    a.train_category, a.train_type,
    coalesce(a.commuter_line, 'none'),
    extract(hour FROM a.scheduled_time AT TIME ZONE 'Europe/Helsinki'),
    extract(isodow FROM a.scheduled_time AT TIME ZONE 'Europe/Helsinki'),
    a.trip_minutes,
    w.obs_time, w.temperature_c, w.wind_speed_ms, w.precip_mm,
    a.delay_minutes >= %(threshold)s
FROM stops a
LEFT JOIN train_stations ts ON ts.station = a.station
LEFT JOIN LATERAL (
    -- FMI hourly values describe the hour ENDING at obs_time. The target hour ended
    -- at least 1 hour before the scheduled arrival; take the latest observation at
    -- or before it, no older than {WEATHER_MAX_AGE_HOURS} hours.
    SELECT o.obs_time, o.temperature_c, o.wind_speed_ms, o.precip_mm
    FROM weather_observations o
    WHERE o.station_id = ts.weather_station_id
      AND o.obs_time <= date_trunc('hour', a.scheduled_time - interval '1 hour', 'UTC')
      AND o.obs_time >  date_trunc('hour', a.scheduled_time - interval '1 hour', 'UTC')
                        - interval '{WEATHER_MAX_AGE_HOURS} hours'
    ORDER BY o.obs_time DESC
    LIMIT 1
) w ON true
WHERE a.stop_type = 'ARRIVAL'
  AND NOT a.cancelled
  AND a.delay_minutes IS NOT NULL
ON CONFLICT (departure_date, train_number, station, scheduled_time) DO UPDATE SET
    weather_obs_time = EXCLUDED.weather_obs_time,
    temperature_c    = EXCLUDED.temperature_c,
    wind_speed_ms    = EXCLUDED.wind_speed_ms,
    precip_mm        = EXCLUDED.precip_mm,
    late             = EXCLUDED.late
"""


def refresh_feature_table(conn, start: date, end: date) -> int:
    """(Re)compute ml_arrivals for departure dates start..end. Safe to rerun."""
    with conn.transaction():
        cur = conn.execute(REFRESH_SQL, {"start": start, "end": end, "threshold": LATE_THRESHOLD_MIN})
    return cur.rowcount


class NotEnoughHistory(RuntimeError):
    pass


def load_dataset(conn, start: date, end: date) -> pd.DataFrame:
    """Training rows between two departure dates (inclusive).

    Fails loudly instead of silently training on a shorter period when the
    requested start is older than the data that exists. Rows without a weather
    observation are left out, because the API refuses to predict without one.
    """
    oldest = conn.execute("SELECT min(departure_date) FROM ml_arrivals").fetchone()[0]
    if oldest is None:
        raise NotEnoughHistory("ml_arrivals is empty. Run: python -m ml.features --days-back N")
    if start < oldest:
        raise NotEnoughHistory(f"Requested start {start} is before the oldest available day {oldest}.")
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT departure_date, train_number, scheduled_time, station, train_category, train_type,
                   commuter_line, hour, weekday, trip_minutes, temperature_c, wind_speed_ms,
                   precip_mm, late::int AS late
            FROM ml_arrivals
            WHERE departure_date BETWEEN %s AND %s AND weather_obs_time IS NOT NULL
            ORDER BY scheduled_time, train_number, station  -- fixed order: same data, same model
            """,
            (start, end),
        )
        cols = [c.name for c in cur.description]
        df = pd.DataFrame(cur.fetchall(), columns=cols)
    for c in ["hour", "weekday"]:
        df[c] = df[c].astype(int)
    for c in ["trip_minutes", "temperature_c", "wind_speed_ms", "precip_mm"]:
        df[c] = df[c].astype(float)
    return df


def time_split(df: pd.DataFrame, test_fraction: float = 0.25):
    """Train on earlier days, test on later days. Never a random split on time series."""
    days = sorted(df["departure_date"].unique())
    n_test = max(1, round(len(days) * test_fraction))
    cutoff = days[-n_test]
    return df[df["departure_date"] < cutoff], df[df["departure_date"] >= cutoff]


def main() -> None:
    import argparse

    from pipeline.db import connect
    from pipeline.sources.digitraffic_trains import finnish_today

    parser = argparse.ArgumentParser(description="Refresh the permanent ml_arrivals table")
    parser.add_argument("--days-back", type=int, default=1,
                        help="Recompute today and this many earlier days (default 1).")
    args = parser.parse_args()
    today = finnish_today()
    with connect() as conn:
        n = refresh_feature_table(conn, today - timedelta(days=args.days_back), today)
    print(f"ml_arrivals: upserted {n} rows for the last {args.days_back + 1} days")


if __name__ == "__main__":
    main()
