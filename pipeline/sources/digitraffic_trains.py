"""Finnish passenger train punctuality from Digitraffic (no API key needed).

API docs: https://www.digitraffic.fi/en/railway-traffic/
Endpoint: GET https://rata.digitraffic.fi/api/v1/trains/{YYYY-MM-DD}
returns every train for that departure date with its timetable rows.

Usage:
    python -m pipeline.sources.digitraffic_trains                 # yesterday and today
    python -m pipeline.sources.digitraffic_trains --date 2026-12-20
"""

import argparse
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


def run(conn, days: list[date], fetch=fetch_trains) -> int:
    """Fetch, clean and load the given days. `fetch` is swappable for tests."""
    with track_run(conn, SOURCE) as run_info:
        total = 0
        for day in days:
            total += upsert_rows(conn, clean_trains(fetch(day)))
        run_info["rows_upserted"] = total
    return total


def default_days(now: datetime | None = None) -> list[date]:
    """Yesterday (to finalise late data) and today (near real time), in Finnish time."""
    today = (now or datetime.now(FINLAND)).astimezone(FINLAND).date()
    return [today - timedelta(days=1), today]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--date", type=date.fromisoformat, action="append",
                        help="Departure date to load (YYYY-MM-DD). Repeatable. Default: yesterday and today.")
    args = parser.parse_args()
    days = args.date or default_days()
    with connect() as conn:
        n = run(conn, days)
    print(f"{SOURCE}: upserted {n} stop rows for {', '.join(d.isoformat() for d in days)}")


if __name__ == "__main__":
    main()
