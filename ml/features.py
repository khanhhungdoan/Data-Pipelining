"""Build the training / prediction table.

Leakage rule: every feature must be known ONE HOUR BEFORE the scheduled arrival.
- Timetable facts (station, train type, scheduled times) are known in advance.
- Weather comes from the full hour that ended at least an hour before arrival.
- Nothing about how this train is actually running (actual times, delays at
  earlier stops) is used: that would be strong but it's the thing we predict.
"""

import pandas as pd

LATE_THRESHOLD_MIN = 3  # same rule as the dashboard: on time = under 3 minutes late
CATEGORICAL = ["station", "train_category", "train_type", "commuter_line"]
NUMERIC = ["hour", "weekday", "trip_minutes", "temperature_c", "wind_speed_ms", "precip_mm"]
FEATURES = CATEGORICAL + NUMERIC
WEATHER = ["temperature_c", "wind_speed_ms", "precip_mm"]

DATASET_SQL = """
WITH stops AS (
    SELECT s.*,
           -- minutes since the train's first scheduled stop: known from the timetable
           extract(epoch FROM s.scheduled_time - min(s.scheduled_time) OVER (
               PARTITION BY s.departure_date, s.train_number)) / 60.0 AS trip_minutes
    FROM train_stops s
    WHERE s.departure_date BETWEEN %(start)s AND %(end)s
)
SELECT
    a.departure_date,
    a.scheduled_time,
    a.station,
    a.train_category,
    a.train_type,
    coalesce(a.commuter_line, 'none')                                   AS commuter_line,
    extract(hour FROM a.scheduled_time AT TIME ZONE 'Europe/Helsinki')::int AS hour,
    extract(isodow FROM a.scheduled_time AT TIME ZONE 'Europe/Helsinki')::int AS weekday,
    a.trip_minutes,
    w.temperature_c,
    w.wind_speed_ms,
    w.precip_mm,
    (a.delay_minutes >= %(threshold)s)::int                             AS late
FROM stops a
LEFT JOIN train_stations ts ON ts.station = a.station
LEFT JOIN weather_observations w
       ON w.station_id = ts.weather_station_id
      -- FMI hourly values describe the hour ENDING at obs_time, so this hour ended
      -- at least 1 hour before the scheduled arrival.
      AND w.obs_time = date_trunc('hour', a.scheduled_time - interval '1 hour', 'UTC')
WHERE a.stop_type = 'ARRIVAL'
  AND NOT a.cancelled
  AND a.delay_minutes IS NOT NULL
ORDER BY a.scheduled_time
"""


def load_dataset(conn, start, end) -> pd.DataFrame:
    """All completed passenger arrivals between two departure dates, with features and label."""
    with conn.cursor() as cur:
        cur.execute(DATASET_SQL, {"start": start, "end": end, "threshold": LATE_THRESHOLD_MIN})
        cols = [c.name for c in cur.description]
        df = pd.DataFrame(cur.fetchall(), columns=cols)
    for c in ["trip_minutes", "temperature_c", "wind_speed_ms", "precip_mm"]:
        df[c] = df[c].astype(float)
    return df


def time_split(df: pd.DataFrame, test_fraction: float = 0.25):
    """Train on earlier days, test on later days. Never a random split on time series."""
    days = sorted(df["departure_date"].unique())
    n_test = max(1, round(len(days) * test_fraction))
    cutoff = days[-n_test]
    return df[df["departure_date"] < cutoff], df[df["departure_date"] >= cutoff]
