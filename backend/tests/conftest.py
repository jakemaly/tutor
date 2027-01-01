import os
from pathlib import Path

import psycopg
import pytest


@pytest.fixture
def database():
    dsn = os.environ.get("TEST_DATABASE_URL")
    if not dsn:
        pytest.skip("TEST_DATABASE_URL is not set")
    with psycopg.connect(dsn, autocommit=True) as conn:
        for path in sorted((Path(__file__).parents[1] / "migrations").glob("*.sql")):
            conn.execute(path.read_text(encoding="utf-8"))
        conn.execute("TRUNCATE chat_admissions, web_search_counts")
    return dsn
