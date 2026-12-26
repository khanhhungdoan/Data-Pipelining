"""Report how much of the hosted database's storage is used.

Raw train_stops and weather are pruned after 30 days, so their size levels off
(~300 MB). ml_arrivals is kept forever and grows ~68 MB a month, so the free
database will eventually fill up and the ingest would start failing. This check
runs at the end of every ingest and warns well before that happens.

    python -m pipeline.storage
"""

import os

from pipeline.db import connect

WARN_SHARE = 0.8


def table_sizes(conn) -> list[tuple[str, int]]:
    return conn.execute(
        """
        SELECT relname, pg_total_relation_size(relid)
        FROM pg_stat_user_tables
        WHERE schemaname = current_schema()
        ORDER BY 2 DESC
        """
    ).fetchall()


def check(conn, limit_mb: float) -> dict:
    total = conn.execute("SELECT pg_database_size(current_database())").fetchone()[0]
    days = conn.execute("SELECT count(DISTINCT departure_date) FROM ml_arrivals").fetchone()[0]
    ml_bytes = conn.execute("SELECT pg_total_relation_size('ml_arrivals')").fetchone()[0]
    used = total / (limit_mb * 1024 * 1024)
    per_month_mb = ml_bytes / days * 30 / 1024 / 1024 if days else None
    months_left = ((limit_mb - total / 1024 / 1024) / per_month_mb) if per_month_mb else None
    return {"total_mb": round(total / 1024 / 1024), "limit_mb": limit_mb, "used_share": round(used, 3),
            "ml_arrivals_mb_per_month": round(per_month_mb, 1) if per_month_mb else None,
            "months_left": round(months_left, 1) if months_left is not None else None,
            "tables": [(n, round(b / 1024 / 1024, 1)) for n, b in table_sizes(conn)]}


def main() -> None:
    # Neon's free plan allows 1 GB per project (checked December 2026).
    limit_mb = float(os.environ.get("DB_SIZE_LIMIT_MB", "1024"))
    with connect() as conn:
        r = check(conn, limit_mb)
    lines = [f"Database: {r['total_mb']} MB of {limit_mb:.0f} MB ({r['used_share']:.0%})."]
    if r["months_left"] is not None:
        if r["months_left"] > 0:
            lines.append(f"ml_arrivals grows about {r['ml_arrivals_mb_per_month']} MB a month: "
                         f"roughly {r['months_left']} months until the limit.")
        else:  # a negative "months left" would read oddly
            lines.append(f"ml_arrivals grows about {r['ml_arrivals_mb_per_month']} MB a month, "
                         "and the database is already over the limit.")
    lines += [f"  {name}: {mb} MB" for name, mb in r["tables"]]
    print("\n".join(lines))
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a") as f:
            f.write("\n\n".join(lines[:2]) + "\n")
    if r["used_share"] >= WARN_SHARE:
        # Shows as a yellow warning on the workflow run, without failing the load.
        print(f"::warning::Database is {r['used_share']:.0%} full. See docs/model.md > Storage limit.")


if __name__ == "__main__":
    main()
