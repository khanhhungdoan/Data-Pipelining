from contextlib import contextmanager

import pytest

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


# The tests below cover main(), the part that runs after every ingest and prints the warning.
# They replace the database with a fixed report, so they run without DATABASE_URL.

@contextmanager
def _no_database():
    yield None


def _run_main(monkeypatch, used_share, months_left=10.0):
    """Run storage.main() with a fake report and return the limit it was called with."""
    calls = []

    def fake_check(conn, limit_mb):
        calls.append(limit_mb)
        return {"total_mb": round(used_share * limit_mb), "limit_mb": limit_mb, "used_share": used_share,
                "ml_arrivals_mb_per_month": 68.0 if months_left is not None else None,
                "months_left": months_left, "tables": [("ml_arrivals", 400.0)]}

    monkeypatch.setattr(storage, "connect", _no_database)
    monkeypatch.setattr(storage, "check", fake_check)
    storage.main()
    return calls[0]


@pytest.fixture
def clean_env(monkeypatch):
    """Start every test without the environment variables main() reads."""
    monkeypatch.delenv("DB_SIZE_LIMIT_MB", raising=False)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)


@pytest.mark.parametrize("used_share, warns", [(0.5, False), (0.799, False), (0.8, True), (0.95, True)])
def test_main_warns_from_80_percent(monkeypatch, capsys, clean_env, used_share, warns):
    _run_main(monkeypatch, used_share)
    assert ("::warning::" in capsys.readouterr().out) is warns


def test_main_uses_1_gb_unless_the_limit_is_set(monkeypatch, clean_env):
    assert _run_main(monkeypatch, 0.5) == 1024
    monkeypatch.setenv("DB_SIZE_LIMIT_MB", "512")
    assert _run_main(monkeypatch, 0.5) == 512


def test_main_skips_the_growth_line_when_there_is_no_model_data(monkeypatch, capsys, clean_env):
    _run_main(monkeypatch, 0.5, months_left=None)
    out = capsys.readouterr().out
    assert "Database: 512 MB of 1024 MB (50%)." in out
    assert "months until the limit" not in out


def test_main_writes_a_short_summary_for_the_github_run_page(monkeypatch, tmp_path, clean_env):
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    _run_main(monkeypatch, 0.5)
    text = summary.read_text()
    assert "Database: 512 MB of 1024 MB (50%)." in text
    assert "roughly 10.0 months until the limit" in text
    assert "ml_arrivals: 400.0 MB" not in text  # the per-table list only goes to the log


def test_main_says_over_the_limit_instead_of_negative_months(monkeypatch, capsys, clean_env):
    _run_main(monkeypatch, 1.05, months_left=-1.2)
    out = capsys.readouterr().out
    assert "already over the limit" in out
    assert "-1.2 months" not in out
    assert "::warning::Database is 105% full" in out
