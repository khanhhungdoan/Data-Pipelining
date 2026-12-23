from pipeline import storage
from pipeline.db import migrate


def test_storage_check_reports_size_and_time_left(db_conn):
    migrate(db_conn)
    db_conn.execute(
        "INSERT INTO ml_arrivals (departure_date, train_number, station, scheduled_time, train_category, "
        "train_type, commuter_line, hour, weekday, trip_minutes, late) "
        "VALUES ('2026-12-01', 1, 'HKI', '2026-12-01 08:00+00', 'Commuter', 'HL', 'R', 10, 2, 5, false)")
    r = storage.check(db_conn, limit_mb=1024)
    assert 0 < r["used_share"] < 1
    assert r["months_left"] > 0
    assert "ml_arrivals" in dict(r["tables"])


def test_storage_check_handles_an_empty_feature_table(db_conn):
    migrate(db_conn)
    assert storage.check(db_conn, limit_mb=1024)["months_left"] is None
