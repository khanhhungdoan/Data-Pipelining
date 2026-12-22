"""Hourly weather observations for all of Finland from FMI open data (no API key).

Docs: https://en.ilmatieteenlaitos.fi/open-data-manual-fmi-wfs-services
Also refreshes the railway station list from Digitraffic and maps each railway
station to its nearest weather station, so delays can be joined to weather.

Usage:
    python -m pipeline.sources.fmi_weather                 # yesterday and today
    python -m pipeline.sources.fmi_weather --days-back 30  # backfill
"""

import argparse
import math
import os
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta, timezone

import requests

from pipeline.db import connect
from pipeline.geo import nearest
from pipeline.runs import track_run
from pipeline.sources.digitraffic_trains import HEADERS as DIGITRAFFIC_HEADERS
from pipeline.sources.digitraffic_trains import default_days, finnish_today

SOURCE = "fmi_weather"
WFS_URL = "https://opendata.fmi.fi/wfs"
STATIONS_URL = "https://rata.digitraffic.fi/api/v1/metadata/stations"
BBOX_FINLAND = "19,59,32,71"
# FMI parameter name -> our column
PARAMETERS = {
    "TA_PT1H_AVG": "temperature_c",
    "WS_PT1H_AVG": "wind_speed_ms",
    "PRA_PT1H_ACC": "precip_mm",
}
DEFAULT_RETENTION_DAYS = 30
NS = {
    "wfs": "http://www.opengis.net/wfs/2.0",
    "gml": "http://www.opengis.net/gml/3.2",
    "BsWfs": "http://xml.fmi.fi/schema/wfs/2.0",
}


def fetch_weather_xml(day: date, timeout: float = 120) -> str:
    """Download one day (00:00-23:00 UTC) of hourly observations for every station."""
    params = {
        "service": "WFS",
        "version": "2.0.0",
        "request": "getFeature",
        "storedquery_id": "fmi::observations::weather::hourly::simple",
        "bbox": BBOX_FINLAND,
        "starttime": f"{day.isoformat()}T00:00:00Z",
        "endtime": f"{day.isoformat()}T23:00:00Z",
        "parameters": ",".join(PARAMETERS),
    }
    resp = requests.get(WFS_URL, params=params, timeout=timeout)
    resp.raise_for_status()
    return resp.text


def parse_weather(xml_text: str) -> list[dict]:
    """Turn FMI's one-value-per-element XML into one row per station and hour."""
    root = ET.fromstring(xml_text)
    rows: dict[tuple[str, str], dict] = {}
    for el in root.iterfind(".//BsWfs:BsWfsElement", NS):
        lat, lon = (float(x) for x in el.findtext(".//gml:pos", namespaces=NS).split())
        station_id = f"{lat:.5f},{lon:.5f}"
        obs_time = el.findtext("BsWfs:Time", namespaces=NS)
        column = PARAMETERS.get(el.findtext("BsWfs:ParameterName", namespaces=NS))
        if column is None:
            continue
        value = float(el.findtext("BsWfs:ParameterValue", namespaces=NS))
        row = rows.setdefault(
            (station_id, obs_time),
            {
                "station_id": station_id,
                "lat": lat,
                "lon": lon,
                "obs_time": datetime.fromisoformat(obs_time.replace("Z", "+00:00")),
                **{c: None for c in PARAMETERS.values()},
            },
        )
        row[column] = None if math.isnan(value) else value  # FMI sends NaN for missing
    return list(rows.values())


def upsert_weather(conn, rows: list[dict]) -> int:
    stations = {(r["station_id"], r["lat"], r["lon"]) for r in rows}
    with conn.transaction(), conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO weather_stations (station_id, lat, lon) VALUES (%s, %s, %s) "
            "ON CONFLICT (station_id) DO NOTHING",
            sorted(stations),
        )
        cur.executemany(
            """
            INSERT INTO weather_observations (station_id, obs_time, temperature_c, wind_speed_ms, precip_mm)
            VALUES (%(station_id)s, %(obs_time)s, %(temperature_c)s, %(wind_speed_ms)s, %(precip_mm)s)
            ON CONFLICT (station_id, obs_time) DO UPDATE SET
                temperature_c = EXCLUDED.temperature_c,
                wind_speed_ms = EXCLUDED.wind_speed_ms,
                precip_mm     = EXCLUDED.precip_mm,
                ingested_at   = now()
            """,
            rows,
        )
    return len(rows)


def fetch_train_stations(timeout: float = 60) -> list[dict]:
    resp = requests.get(STATIONS_URL, headers=DIGITRAFFIC_HEADERS, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def refresh_station_mapping(conn, stations: list[dict]) -> int:
    """Store Finnish railway stations, each linked to its nearest weather station.

    Only weather stations that reported a temperature in the last 7 days count,
    so stations that went offline are not picked.
    """
    candidates = conn.execute(
        """
        SELECT s.station_id, s.lat, s.lon FROM weather_stations s
        WHERE EXISTS (
            SELECT 1 FROM weather_observations o
            WHERE o.station_id = s.station_id
              AND o.temperature_c IS NOT NULL
              AND o.obs_time > (SELECT max(obs_time) FROM weather_observations) - interval '7 days'
        )
        """
    ).fetchall()
    if not candidates:
        return 0
    rows = []
    for s in stations:
        if s.get("countryCode") != "FI":
            continue
        wid, km = nearest(s["latitude"], s["longitude"], candidates)
        rows.append((s["stationShortCode"], s["stationName"], s["latitude"], s["longitude"],
                     bool(s.get("passengerTraffic")), wid, round(km, 2)))
    with conn.transaction(), conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO train_stations
                (station, name, lat, lon, passenger_traffic, weather_station_id, weather_distance_km)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (station) DO UPDATE SET
                name = EXCLUDED.name, lat = EXCLUDED.lat, lon = EXCLUDED.lon,
                passenger_traffic = EXCLUDED.passenger_traffic,
                weather_station_id = EXCLUDED.weather_station_id,
                weather_distance_km = EXCLUDED.weather_distance_km
            """,
            rows,
        )
    return len(rows)


def prune_old_weather(conn, retention_days: int, today: date) -> None:
    cutoff = datetime.combine(today - timedelta(days=retention_days), datetime.min.time(), timezone.utc)
    with conn.transaction():
        conn.execute("DELETE FROM weather_observations WHERE obs_time < %s", (cutoff,))


def run(conn, days: list[date], fetch=fetch_weather_xml, fetch_stations=fetch_train_stations,
        retention_days: int = DEFAULT_RETENTION_DAYS, today: date | None = None) -> int:
    with track_run(conn, SOURCE) as run_info:
        total = 0
        for day in days:
            total += upsert_weather(conn, parse_weather(fetch(day)))
        refresh_station_mapping(conn, fetch_stations())
        prune_old_weather(conn, retention_days, today or finnish_today())
        run_info["rows_upserted"] = total
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--days-back", type=int, default=1,
                        help="Load today and this many earlier days (default 1).")
    args = parser.parse_args()
    days = default_days(days_back=args.days_back)
    retention = int(os.environ.get("WEATHER_RETENTION_DAYS", DEFAULT_RETENTION_DAYS))
    with connect() as conn:
        n = run(conn, days, retention_days=retention)
    print(f"{SOURCE}: upserted {n} station-hours for {', '.join(d.isoformat() for d in days)}")


if __name__ == "__main__":
    main()
