"""Finnish passenger train punctuality from Digitraffic (no API key needed).

API docs: https://www.digitraffic.fi/en/railway-traffic/
Endpoint: GET https://rata.digitraffic.fi/api/v1/trains/{YYYY-MM-DD}
returns every train for that departure date with its timetable rows.

Usage:
    python -m pipeline.sources.digitraffic_trains                 # yesterday and today
    python -m pipeline.sources.digitraffic_trains --date 2026-12-20
    python -m pipeline.sources.digitraffic_trains --days-back 7   # backfill a week
"""

import argparse
import os
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import requests

from pipeline.db import connect
from pipeline.runs import track_run

SOURCE = "digitraffic_trains"
API_URL = "https://rata.digitraffic.fi/api/v1/trains/{day}"
# Digitraffic asks clients to identify themselves. Use an app name, never personal data.
HEADERS = {"Digitraffic-User": "data-pipelining-portfolio", "Accept-Encoding": "gzip"}
PASSENGER_CATEGORIES = {"Long-distance", "Commuter"}
FINLAND = ZoneInfo("Europe/Helsinki")
# Raw stops older than this are deleted; daily aggregates are kept forever.
DEFAULT_RETENTION_DAYS = 30


def fetch_trains(day: date, timeout: float = 60) -> list[dict]:
    """Download all trains for one departure date."""
    resp = requests.get(API_URL.format(day=day.isoformat()), headers=HEADERS, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def _parse_time(value: str | None) -> datetime | None:
    # API times look like "2026-12-20T04:54:07.000Z" (UTC).
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def clean_trains(trains: list[dict]) -> list[dict]:
    """Turn raw API trains into one flat row per passenger stop.

    Keeps passenger trains only (not cargo, shunting, etc.) and only stops
    where passengers can get on or off (commercialStop is true).
    """
    rows = []
    for train in trains:
        if train.get("trainCategory") not in PASSENGER_CATEGORIES:
            continue
        for stop in train.get("timeTableRows", []):
            if not stop.get("commercialStop"):
                continue
            actual = _parse_time(stop.get("actualTime"))
            rows.append(
                {
                    "departure_date": date.fromisoformat(train["departureDate"]),
                    "train_number": train["trainNumber"],
                    "train_type": train["trainType"],
                    "train_category": train["trainCategory"],
                    "commuter_line": train.get("commuterLineID") or None,
                    "station": stop["stationShortCode"],
                    "stop_type": stop["type"],
                    "scheduled_time": _parse_time(stop["scheduledTime"]),
                    "actual_time": actual,
                    # differenceInMinutes can also be an estimate before the train
                    # arrives; only trust it once an actual time exists.
                    "delay_minutes": stop.get("differenceInMinutes") if actual else None,
                    "cancelled": bool(stop.get("cancelled") or train.get("cancelled")),
                }
            )
    return rows


UPSERT_SQL = """
INSERT INTO train_stops (
    departure_date, train_number, train_type, train_category, commuter_line,
    station, stop_type, scheduled_time, actual_time, delay_minutes, cancelled
) VALUES (
    %(departure_date)s, %(train_number)s, %(train_type)s, %(train_category)s, %(commuter_line)s,
    %(station)s, %(stop_type)s, %(scheduled_time)s, %(actual_time)s, %(delay_minutes)s, %(cancelled)s
)
ON CONFLICT (departure_date, train_number, station, stop_type, scheduled_time) DO UPDATE SET
    actual_time   = EXCLUDED.actual_time,
    delay_minutes = EXCLUDED.delay_minutes,
    cancelled     = EXCLUDED.cancelled,
    ingested_at   = now()
"""


def upsert_rows(conn, rows: list[dict]) -> int:
    """Insert new stops and update existing ones in one transaction."""
    with conn.transaction(), conn.cursor() as cur:
        cur.executemany(UPSERT_SQL, rows)
    return len(rows)


REFRESH_DAILY_SQL = """
INSERT INTO station_punctuality_daily
    (departure_date, station, train_category, arrivals, avg_delay_minutes, on_time_pct)
SELECT departure_date, station, train_category, arrivals, avg_delay_minutes, on_time_pct
FROM daily_station_punctuality
WHERE departure_date = ANY(%s)
ON CONFLICT (departure_date, station, train_category) DO UPDATE SET
    arrivals          = EXCLUDED.arrivals,
    avg_delay_minutes = EXCLUDED.avg_delay_minutes,
    on_time_pct       = EXCLUDED.on_time_pct,
    updated_at        = now()
"""


def refresh_daily(conn, days: list[date]) -> None:
    """Recompute the stored daily aggregates for the days just loaded."""
    with conn.transaction():
        conn.execute(REFRESH_DAILY_SQL, (days,))


def prune_old_stops(conn, retention_days: int, today: date) -> int:
    """Delete raw stops older than the retention window. Returns rows deleted."""
    cutoff = today - timedelta(days=retention_days)
    with conn.transaction():
        cur = conn.execute("DELETE FROM train_stops WHERE departure_date < %s", (cutoff,))
    return cur.rowcount


def run(conn, days: list[date], fetch=fetch_trains,
        retention_days: int = DEFAULT_RETENTION_DAYS, today: date | None = None) -> int:
    """Fetch, clean and load the given days, refresh aggregates, prune old raw rows.

    `fetch` and `today` are swappable for tests.
    """
    with track_run(conn, SOURCE) as run_info:
        total = 0
        for day in days:
            total += upsert_rows(conn, clean_trains(fetch(day)))
        refresh_daily(conn, days)
        prune_old_stops(conn, retention_days, today or finnish_today())
        run_info["rows_upserted"] = total
    return total


def finnish_today(now: datetime | None = None) -> date:
    return (now or datetime.now(FINLAND)).astimezone(FINLAND).date()


def default_days(now: datetime | None = None, days_back: int = 1) -> list[date]:
    """Today plus `days_back` earlier days, in Finnish time.

    The default (yesterday and today) finalises late data from yesterday and
    keeps today near real time.
    """
    today = finnish_today(now)
    return [today - timedelta(days=n) for n in range(days_back, -1, -1)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--date", type=date.fromisoformat, action="append",
                        help="Departure date to load (YYYY-MM-DD). Repeatable. Default: yesterday and today.")
    parser.add_argument("--days-back", type=int, default=1,
                        help="Without --date: load today and this many earlier days (default 1).")
    args = parser.parse_args()
    days = args.date or default_days(days_back=args.days_back)
    retention = int(os.environ.get("TRAIN_STOPS_RETENTION_DAYS", DEFAULT_RETENTION_DAYS))
    with connect() as conn:
        n = run(conn, days, retention_days=retention)
    print(f"{SOURCE}: upserted {n} stop rows for {', '.join(d.isoformat() for d in days)}")


if __name__ == "__main__":
    main()
