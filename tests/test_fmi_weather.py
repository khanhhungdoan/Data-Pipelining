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
