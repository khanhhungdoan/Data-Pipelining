import json
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from pipeline.db import migrate
from pipeline.geo import haversine_km, nearest
from pipeline.sources import fmi_weather as fw

FIXTURES = Path(__file__).parent / "fixtures"
# Real FMI response for 21 Dec 2026, trimmed to two stations (one near Porvoo, one on Åland).
XML = (FIXTURES / "fmi_sample.xml").read_text()
# Real Digitraffic station metadata for six stations.
STATIONS = json.loads((FIXTURES / "stations_sample.json").read_text())
PORVOO = "60.30373,25.54916"
ALAND = "60.12735,19.90038"


def test_haversine_helsinki_tampere_is_about_160_km():
    assert haversine_km(60.1714, 24.9414, 61.4982, 23.7735) == pytest.approx(160, abs=5)


def test_nearest_picks_closest_candidate():
    sid, km = nearest(60.17, 24.94, [("far", 60.13, 19.90), ("near", 60.30, 25.55)])
    assert sid == "near" and km < 50


def test_parse_pivots_one_row_per_station_and_hour():
    rows = fw.parse_weather(XML)
    keyed = {(r["station_id"], r["obs_time"]): r for r in rows}
    assert len(rows) == 4  # 2 stations x 2 hours
    r = keyed[(PORVOO, datetime(2026, 12, 21, 0, tzinfo=timezone.utc))]
    assert r["temperature_c"] == 3.1 and r["wind_speed_ms"] == 2.8


def test_parse_turns_fmi_nan_into_none():
    rows = fw.parse_weather(XML)
    porvoo = [r for r in rows if r["station_id"] == PORVOO]
    assert all(r["precip_mm"] is None for r in porvoo)
    # A parameter missing from the response entirely is also None.
    aland_01 = next(r for r in rows if r["station_id"] == ALAND and r["obs_time"].hour == 1)
    assert aland_01["wind_speed_ms"] is None


def test_run_loads_weather_and_maps_train_stations(db_conn):
    migrate(db_conn)
    fw.run(db_conn, [date(2026, 12, 21)], fetch=lambda d: XML, fetch_stations=lambda: STATIONS,
           today=date(2026, 12, 22))
    fw.run(db_conn, [date(2026, 12, 21)], fetch=lambda d: XML, fetch_stations=lambda: STATIONS,
           today=date(2026, 12, 22))  # rerun: no duplicates
    assert db_conn.execute("SELECT count(*) FROM weather_observations").fetchone()[0] == 4
    mapping = dict(db_conn.execute("SELECT station, weather_station_id FROM train_stations").fetchall())
    assert mapping["HKI"] == PORVOO  # mainland station, not Åland
    assert set(mapping) == {"HKI", "PSL", "SPL", "KE", "JP", "TPE"}


def test_old_weather_is_pruned(db_conn):
    migrate(db_conn)
    fw.run(db_conn, [date(2026, 12, 21)], fetch=lambda d: XML, fetch_stations=lambda: STATIONS,
           today=date(2026, 12, 22))
    fw.run(db_conn, [], fetch=lambda d: XML, fetch_stations=lambda: STATIONS,
           retention_days=30, today=date(2027, 2, 1))
    assert db_conn.execute("SELECT count(*) FROM weather_observations").fetchone()[0] == 0


def test_nearest_without_candidates_raises():
    with pytest.raises(ValueError):
        nearest(60.17, 24.94, [])


# refresh_station_mapping() decides which weather station's data every train stop is joined to,
# so a wrong link quietly feeds the wrong weather into the dashboard and the delay model.


def _weather_row(station_id, obs_time, temperature_c):
    lat, lon = (float(x) for x in station_id.split(","))
    return {"station_id": station_id, "lat": lat, "lon": lon, "obs_time": obs_time,
            "temperature_c": temperature_c, "wind_speed_ms": None, "precip_mm": None}


def test_station_mapping_skips_stations_outside_finland(db_conn):
    migrate(db_conn)
    fw.upsert_weather(db_conn, fw.parse_weather(XML))
    # Made-up station for the test: only the countryCode matters.
    abroad = {"countryCode": "XX", "latitude": 60.6, "longitude": 28.7, "passengerTraffic": True,
              "stationName": "Abroad", "stationShortCode": "ABR"}
    n = fw.refresh_station_mapping(db_conn, STATIONS + [abroad])
    stored = {r[0] for r in db_conn.execute("SELECT station FROM train_stations").fetchall()}
    assert n == 6
    assert stored == {"HKI", "PSL", "SPL", "KE", "JP", "TPE"}


def test_station_mapping_ignores_weather_stations_that_stopped_reporting(db_conn):
    migrate(db_conn)
    newest = datetime(2026, 12, 21, 12, tzinfo=timezone.utc)
    at_helsinki = "60.17136,24.94144"      # same place as HKI, last temperature 20 days ago
    near_helsinki = "60.19869,24.93352"    # next to PSL, reports recently but never a temperature
    fw.upsert_weather(db_conn, [
        _weather_row(at_helsinki, datetime(2026, 12, 1, 12, tzinfo=timezone.utc), -4.0),
        _weather_row(near_helsinki, newest, None),
        _weather_row(PORVOO, newest, 3.1),
    ])
    fw.refresh_station_mapping(db_conn, STATIONS)
    mapping = dict(db_conn.execute("SELECT station, weather_station_id FROM train_stations").fetchall())
    # Porvoo is about 35 km from Helsinki, but it is the only station with a recent temperature.
    assert mapping["HKI"] == PORVOO
    assert set(mapping.values()) == {PORVOO}


def test_station_mapping_without_weather_data_stores_nothing(db_conn):
    migrate(db_conn)
    assert fw.refresh_station_mapping(db_conn, STATIONS) == 0
    assert db_conn.execute("SELECT count(*) FROM train_stations").fetchone()[0] == 0
