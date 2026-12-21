import os

import psycopg
import pytest


@pytest.fixture
def db_conn():
    """A connection to a throwaway schema, so tests never touch real tables.

    Skips the test when DATABASE_URL is not set (e.g. no local database running).
    """
    url = os.environ.get("DATABASE_URL")
    if not url:
        pytest.skip("DATABASE_URL not set; start the Docker database to run DB tests")
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute("DROP SCHEMA IF EXISTS test_pipeline CASCADE")
        conn.execute("CREATE SCHEMA test_pipeline")
        conn.execute("SET search_path TO test_pipeline")
        yield conn
        conn.execute("DROP SCHEMA test_pipeline CASCADE")
