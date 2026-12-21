"""Record each pipeline run in ingest_runs, so failures are visible later."""

from contextlib import contextmanager

import psycopg


@contextmanager
def track_run(conn: psycopg.Connection, source: str):
    """Log a run as 'running', then mark it 'success' or 'failed'.

    Usage:
        with track_run(conn, "digitraffic_trains") as run:
            run["rows_upserted"] = load(...)
    """
    run_id = conn.execute(
        "INSERT INTO ingest_runs (source) VALUES (%s) RETURNING id", (source,)
    ).fetchone()[0]
    run = {"rows_upserted": None}
    try:
        yield run
    except Exception as exc:
        conn.execute(
            "UPDATE ingest_runs SET status = 'failed', finished_at = now(), error = %s WHERE id = %s",
            (f"{type(exc).__name__}: {exc}"[:2000], run_id),
        )
        raise
    conn.execute(
        "UPDATE ingest_runs SET status = 'success', finished_at = now(), rows_upserted = %s WHERE id = %s",
        (run["rows_upserted"], run_id),
    )
