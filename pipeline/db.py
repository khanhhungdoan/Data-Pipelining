"""Database connection and a minimal migration runner.

Migrations are plain SQL files in db/migrations, applied in name order.
Each applied file is recorded in schema_migrations, so running this again
only applies new files. This works the same against local Docker and a
hosted database, unlike Docker's init scripts which only run locally.

Usage: python -m pipeline.db
"""

from pathlib import Path

import psycopg

from pipeline.config import database_url

MIGRATIONS_DIR = Path(__file__).resolve().parent.parent / "db" / "migrations"


def connect(url: str | None = None) -> psycopg.Connection:
    # autocommit: each migrate() step manages its own transaction explicitly.
    return psycopg.connect(url or database_url(), autocommit=True)


def migrate(conn: psycopg.Connection, migrations_dir: Path = MIGRATIONS_DIR) -> list[str]:
    """Apply pending migrations. Returns the names of files applied this run."""
    with conn.transaction():
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                name        text PRIMARY KEY,
                applied_at  timestamptz NOT NULL DEFAULT now()
            )
            """
        )
    applied = {row[0] for row in conn.execute("SELECT name FROM schema_migrations")}

    newly_applied = []
    for path in sorted(migrations_dir.glob("*.sql")):
        if path.name in applied:
            continue
        # One transaction per file: a broken migration leaves no half-applied state.
        with conn.transaction():
            conn.execute(path.read_text(encoding="utf-8"))
            conn.execute("INSERT INTO schema_migrations (name) VALUES (%s)", (path.name,))
        newly_applied.append(path.name)
    return newly_applied


def main() -> None:
    with connect() as conn:
        done = migrate(conn)
    print(f"Applied {len(done)} migration(s): {', '.join(done) or 'none, already up to date'}")


if __name__ == "__main__":
    main()
