"""The dlt version of the train loader (experiment), tested offline with DuckDB."""

import copy
import os
from datetime import date

import pytest

dlt = pytest.importorskip("dlt")
duckdb = pytest.importorskip("duckdb")

from pipeline import dlt_trains  # noqa: E402
from pipeline.sources.digitraffic_trains import clean_trains  # noqa: E402
from tests.test_digitraffic_trains import SAMPLE  # noqa: E402

os.environ.setdefault("RUNTIME__DLTHUB_TELEMETRY", "false")  # no usage reports from tests


def fake_fetch(calls, extra_field=None):
    def fetch(day):
        calls.append(day)
        trains = copy.deepcopy(SAMPLE)
        for t in trains:
            t["departureDate"] = day.isoformat()
            if extra_field:
                t[extra_field] = "new value"
        return trains
    return fetch


@pytest.fixture
def pipeline(tmp_path):
    db = str(tmp_path / "t.duckdb")
    return dlt_trains.make_pipeline(dlt.destinations.duckdb(db), pipelines_dir=str(tmp_path / "pipes")), db


def count(db, table):
    with duckdb.connect(db, read_only=True) as con:
        return con.execute(f"SELECT count(*) FROM dlt_trains.{table}").fetchone()[0]


def test_running_twice_for_the_same_day_does_not_double_rows(pipeline):
    p, db = pipeline
    day = date(2026, 12, 20)
    for _ in range(2):
        dlt_trains.run(p, day, fetch=fake_fetch([]), today=day)
        assert count(db, "trains") == 3  # passenger trains only, cargo left out
        # Same stops as the main loader keeps: commercial stops of passenger trains.
        assert count(db, "trains__time_table_rows") == len(clean_trains(SAMPLE))


def test_later_runs_only_load_from_the_last_loaded_day(pipeline):
    p, db = pipeline
    calls = []
    dlt_trains.run(p, date(2026, 12, 20), fetch=fake_fetch(calls), today=date(2026, 12, 22))
    assert calls == [date(2026, 12, 20), date(2026, 12, 21), date(2026, 12, 22)]
    calls.clear()
    dlt_trains.run(p, date(2026, 12, 20), fetch=fake_fetch(calls), today=date(2026, 12, 23))
    # Reloads the last loaded day (lag of 1 day) plus the new one, not the whole history.
    assert calls == [date(2026, 12, 22), date(2026, 12, 23)]
    assert count(db, "trains") == 3 * 4


def test_a_new_api_field_becomes_a_new_column(pipeline):
    p, db = pipeline
    day = date(2026, 12, 20)
    dlt_trains.run(p, day, fetch=fake_fetch([], extra_field="newField"), today=day)
    with duckdb.connect(db, read_only=True) as con:
        cols = [r[0] for r in con.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = 'dlt_trains' AND table_name = 'trains'").fetchall()]
    assert "new_field" in cols
