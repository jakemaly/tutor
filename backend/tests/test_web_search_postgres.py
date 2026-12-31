import os
import threading
from pathlib import Path

import psycopg
import pytest

from app.search_limits import PostgresSearchLimits

TEST_DSN = os.environ.get("TEST_DATABASE_URL")
MIGRATIONS = Path(__file__).resolve().parents[1] / "migrations"
needs_postgres = pytest.mark.skipif(not TEST_DSN, reason="TEST_DATABASE_URL is not set")


@pytest.fixture
def database():
    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        for migration in sorted(MIGRATIONS.glob("*.sql")):
            conn.execute(migration.read_text(encoding="utf-8"))
        conn.execute("TRUNCATE web_search_counts")
    return TEST_DSN


@needs_postgres
def test_postgres_limits_and_concurrency(database):
    limits = PostgresSearchLimits(database, per_guest=2, global_limit=10)
    assert limits.count("guest-a") is True
    assert limits.count("guest-a") is True
    assert limits.count("guest-a") is False
    assert limits.count("guest-b") is True
    results = []
    barrier = threading.Barrier(2)
    def worker():
        barrier.wait()
        results.append(PostgresSearchLimits(database, per_guest=20, global_limit=150).count("race"))
    threads = [threading.Thread(target=worker) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results == [True, True]
    with psycopg.connect(database) as conn:
        conn.execute("DELETE FROM web_search_counts WHERE kind = 'global'")
    assert PostgresSearchLimits(database, per_guest=20, global_limit=1).count("x") is True
    assert PostgresSearchLimits(database, per_guest=20, global_limit=1).count("y") is False
