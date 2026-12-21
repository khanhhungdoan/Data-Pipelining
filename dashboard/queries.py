"""SQL queries behind the dashboard, kept separate from the UI so they can be tested."""

import pandas as pd
import psycopg


def _frame(conn: psycopg.Connection, sql: str, params=None) -> pd.DataFrame:
    with conn.cursor() as cur:
        cur.execute(sql, params)
        cols = [c.name for c in cur.description]
        return pd.DataFrame(cur.fetchall(), columns=cols)


def available_days(conn) -> list:
    df = _frame(conn, "SELECT DISTINCT departure_date FROM station_punctuality_daily ORDER BY 1 DESC")
    return list(df["departure_date"])


def national_daily(conn) -> pd.DataFrame:
    """On-time % and average delay per day and category, weighted by number of arrivals."""
    return _frame(
        conn,
        """
        SELECT departure_date AS day,
               train_category AS category,
               sum(arrivals)::int AS arrivals,
               round(sum(on_time_pct * arrivals) / sum(arrivals), 1)::float AS on_time_pct,
               round(sum(avg_delay_minutes * arrivals) / sum(arrivals), 2)::float AS avg_delay_minutes
        FROM station_punctuality_daily
        GROUP BY 1, 2
        ORDER BY 1, 2
        """,
    )


def worst_stations(conn, day, category: str, min_arrivals: int = 20, limit: int = 10) -> pd.DataFrame:
    """Stations with the lowest on-time % that day (ignoring very small stations)."""
    return _frame(
        conn,
        """
        SELECT station, arrivals, on_time_pct::float, avg_delay_minutes::float
        FROM station_punctuality_daily
        WHERE departure_date = %s AND train_category = %s AND arrivals >= %s
        ORDER BY on_time_pct ASC, arrivals DESC
        LIMIT %s
        """,
        (day, category, min_arrivals, limit),
    )


def worst_stations_by_day(conn, days: int = 60, min_arrivals: int = 20, limit: int = 10) -> pd.DataFrame:
    """Least punctual stations for every recent day and category, in ONE query.

    The dashboard used to run one query per day and category, which meant
    ~120 round trips to the hosted database and a slow first page load.
    """
    return _frame(
        conn,
        """
        WITH recent AS (
            SELECT DISTINCT departure_date FROM station_punctuality_daily
            ORDER BY departure_date DESC LIMIT %s
        ), ranked AS (
            SELECT s.departure_date AS day, s.train_category AS category, s.station,
                   s.arrivals, s.on_time_pct::float AS on_time_pct,
                   s.avg_delay_minutes::float AS avg_delay_minutes,
                   row_number() OVER (
                       PARTITION BY s.departure_date, s.train_category
                       ORDER BY s.on_time_pct ASC, s.arrivals DESC
                   ) AS rank
            FROM station_punctuality_daily s
            JOIN recent USING (departure_date)
            WHERE s.arrivals >= %s
        )
        SELECT day, category, station, arrivals, on_time_pct, avg_delay_minutes
        FROM ranked WHERE rank <= %s
        ORDER BY day DESC, category, rank
        """,
        (days, min_arrivals, limit),
    )


def recent_runs(conn, limit: int = 10) -> pd.DataFrame:
    return _frame(
        conn,
        """
        SELECT started_at, source, status, rows_upserted,
               round(extract(epoch FROM finished_at - started_at)::numeric, 1)::float AS seconds,
               error
        FROM ingest_runs ORDER BY id DESC LIMIT %s
        """,
        (limit,),
    )
