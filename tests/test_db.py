from datetime import datetime, timezone

from pipeline.db import MIGRATIONS_DIR, migrate


def test_migrate_creates_tables_and_is_rerunnable(db_conn):
    first = migrate(db_conn)
    assert first == sorted(p.name for p in MIGRATIONS_DIR.glob("*.sql"))
    assert first[0] == "001_init.sql"
    assert migrate(db_conn) == []  # second run applies nothing


def test_observation_primary_key_supports_upsert(db_conn):
    migrate(db_conn)
    db_conn.execute("INSERT INTO series (source, series_id, name, unit) VALUES ('fmi', '100971:t2m', 'Helsinki Kaisaniemi temperature', 'degC')")
    upsert = """
        INSERT INTO observations (source, series_id, start_time, value)
        VALUES ('fmi', '100971:t2m', %s, %s)
        ON CONFLICT (source, series_id, start_time) DO UPDATE SET value = EXCLUDED.value
    """
    t = datetime(2026, 12, 21, 12, tzinfo=timezone.utc)
    db_conn.execute(upsert, (t, -3.5))
    db_conn.execute(upsert, (t, -3.2))  # same timestamp: update, not duplicate
    rows = db_conn.execute("SELECT value FROM observations").fetchall()
    assert rows == [(-3.2,)]
