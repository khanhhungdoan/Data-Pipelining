import sys
from datetime import date
from pathlib import Path

from pipeline.db import migrate
from pipeline.sources import digitraffic_trains as dt
from tests.test_digitraffic_trains import SAMPLE

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "dashboard"))
import queries  # noqa: E402


def test_dashboard_queries_return_expected_shapes(db_conn):
    migrate(db_conn)
    dt.run(db_conn, [date(2026, 12, 20)], fetch=lambda d: SAMPLE, today=date(2026, 12, 21))

    assert queries.available_days(db_conn) == [date(2026, 12, 20)]

    national = queries.national_daily(db_conn)
    assert set(national["category"]) == {"Commuter", "Long-distance"}
    assert national["on_time_pct"].between(0, 100).all()

    worst = queries.worst_stations(db_conn, date(2026, 12, 20), "Long-distance", min_arrivals=1)
    assert worst.iloc[0]["station"] == "SPL"  # the 7-minute-late arrival

    runs = queries.recent_runs(db_conn)
    assert runs.iloc[0]["status"] == "success"


def test_worst_stations_by_day_matches_single_day_query(db_conn):
    migrate(db_conn)
    dt.run(db_conn, [date(2026, 12, 20)], fetch=lambda d: SAMPLE, today=date(2026, 12, 21))
    combined = queries.worst_stations_by_day(db_conn, min_arrivals=1)
    one = queries.worst_stations(db_conn, date(2026, 12, 20), "Long-distance", min_arrivals=1)
    from_combined = combined[(combined["category"] == "Long-distance")]["station"].tolist()
    assert from_combined == one["station"].tolist()
