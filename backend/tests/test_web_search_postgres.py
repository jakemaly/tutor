import threading

import psycopg
import pytest

from app.search_limits import SEARCH_LOCK_KEY, PostgresSearchLimits, SearchUnavailable


def test_postgres_limits_and_concurrency(database):
    limits = PostgresSearchLimits(database, per_guest=2, global_limit=10)
    assert limits.count("guest-a") is True
    assert limits.count("guest-a") is True
    assert limits.count("guest-a") is False
    assert limits.count("guest-b") is True
    results: list[bool] = []
    barrier = threading.Barrier(10)

    def worker():
        barrier.wait()
        results.append(PostgresSearchLimits(database, per_guest=3, global_limit=100).count("race"))

    threads = [threading.Thread(target=worker) for _ in range(10)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results.count(True) == 3
    with psycopg.connect(database) as conn:
        conn.execute("DELETE FROM web_search_counts WHERE kind = 'global'")
    assert PostgresSearchLimits(database, per_guest=20, global_limit=1).count("x") is True
    assert PostgresSearchLimits(database, per_guest=20, global_limit=1).count("y") is False


def test_a_stalled_worker_does_not_block_other_searches(database):
    with psycopg.connect(database) as stalled:
        stalled.execute("SELECT pg_advisory_xact_lock(%s)", (SEARCH_LOCK_KEY,))
        with pytest.raises(SearchUnavailable):
            PostgresSearchLimits(database, per_guest=2, global_limit=10).count("guest")
