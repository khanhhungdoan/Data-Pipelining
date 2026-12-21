import json
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from pipeline.db import migrate
from pipeline.sources import digitraffic_trains as dt

# Real API response for 2026-12-20, trimmed to four trains: one long-distance (IC 1),
# one commuter (HL 1537), one cargo (T 2003) and one cancelled passenger train (S 58).
SAMPLE = json.loads((Path(__file__).parent / "fixtures" / "trains_sample.json").read_text())


def test_clean_keeps_only_passenger_commercial_stops():
    rows = dt.clean_trains(SAMPLE)
    assert {r["train_number"] for r in rows} == {1, 1537, 58}  # cargo train dropped
    assert len(rows) == 8  # non-commercial stops (e.g. LOP, ILA) dropped
    assert all(r["train_category"] in {"Long-distance", "Commuter"} for r in rows)


def test_clean_parses_times_and_delay():
    rows = dt.clean_trains(SAMPLE)
    spl = next(r for r in rows if r["train_number"] == 1 and r["station"] == "SPL")
    assert spl["stop_type"] == "ARRIVAL"
    assert spl["delay_minutes"] == 7
    assert spl["scheduled_time"].tzinfo is not None
    assert spl["departure_date"] == date(2026, 12, 20)


def test_clean_marks_cancelled_and_has_no_delay():
    rows = dt.clean_trains(SAMPLE)
    cancelled = [r for r in rows if r["train_number"] == 58]
    assert cancelled and all(r["cancelled"] for r in cancelled)
    assert all(r["actual_time"] is None and r["delay_minutes"] is None for r in cancelled)


def test_commuter_line_empty_string_becomes_none():
    rows = dt.clean_trains(SAMPLE)
    assert next(r for r in rows if r["train_number"] == 1)["commuter_line"] is None
    assert next(r for r in rows if r["train_number"] == 1537)["commuter_line"] == "H"


def test_default_days_uses_finnish_date():
    # 23:30 UTC on 20 Dec is already 21 Dec in Finland (UTC+2).
    now = datetime(2026, 12, 20, 23, 30, tzinfo=timezone.utc)
    assert dt.default_days(now) == [date(2026, 12, 20), date(2026, 12, 21)]


def test_run_loads_idempotently_and_logs_run(db_conn):
    migrate(db_conn)
    day = date(2026, 12, 20)
    dt.run(db_conn, [day], fetch=lambda d: SAMPLE, today=date(2026, 12, 21))
    dt.run(db_conn, [day], fetch=lambda d: SAMPLE, today=date(2026, 12, 21))  # rerun must not duplicate
    assert db_conn.execute("SELECT count(*) FROM train_stops").fetchone()[0] == 8
    runs = db_conn.execute("SELECT status, rows_upserted FROM ingest_runs ORDER BY id").fetchall()
    assert runs == [("success", 8), ("success", 8)]


def test_failed_fetch_is_logged(db_conn):
    migrate(db_conn)

    def broken_fetch(day):
        raise ConnectionError("API down")

    with pytest.raises(ConnectionError):
        dt.run(db_conn, [date(2026, 12, 20)], fetch=broken_fetch)
    status, error = db_conn.execute("SELECT status, error FROM ingest_runs").fetchone()
    assert status == "failed" and "API down" in error


def test_punctuality_view(db_conn):
    migrate(db_conn)
    dt.run(db_conn, [date(2026, 12, 20)], fetch=lambda d: SAMPLE, today=date(2026, 12, 21))
    rows = db_conn.execute(
        "SELECT station, train_category, arrivals, on_time_pct FROM daily_station_punctuality "
        "WHERE station IN ('PSL', 'SPL') ORDER BY station, train_category"
    ).fetchall()
    # PSL: IC 1 and HL 1537 both arrived 0-1 min late. SPL: IC 1 arrived 7 min late.
    assert [(s, c, n, float(p)) for s, c, n, p in rows] == [
        ("PSL", "Commuter", 1, 100.0),
        ("PSL", "Long-distance", 1, 100.0),
        ("SPL", "Long-distance", 1, 0.0),
    ]


def test_default_days_back_for_backfill():
    now = datetime(2026, 12, 21, 12, tzinfo=timezone.utc)
    assert dt.default_days(now, days_back=3) == [
        date(2026, 12, 18), date(2026, 12, 19), date(2026, 12, 20), date(2026, 12, 21)
    ]


def test_run_stores_daily_aggregates(db_conn):
    migrate(db_conn)
    dt.run(db_conn, [date(2026, 12, 20)], fetch=lambda d: SAMPLE, today=date(2026, 12, 21))
    stored = db_conn.execute(
        "SELECT station, train_category, arrivals FROM station_punctuality_daily "
        "WHERE station = 'SPL'"
    ).fetchall()
    assert stored == [("SPL", "Long-distance", 1)]


def test_old_raw_stops_are_pruned_but_aggregates_kept(db_conn):
    migrate(db_conn)
    # Load 20 Dec, then pretend it's 40 days later with a 30-day retention window.
    dt.run(db_conn, [date(2026, 12, 20)], fetch=lambda d: SAMPLE, today=date(2026, 12, 21))
    dt.run(db_conn, [], fetch=lambda d: [], retention_days=30, today=date(2027, 1, 29))
    assert db_conn.execute("SELECT count(*) FROM train_stops").fetchone()[0] == 0
    assert db_conn.execute("SELECT count(*) FROM station_punctuality_daily").fetchone()[0] > 0
