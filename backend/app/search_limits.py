"""Shared daily web-search counters."""

import os
from contextvars import ContextVar
from datetime import UTC, date, datetime
from threading import Lock

import psycopg

SEARCH_LOCK_KEY = 84_000_002


class SearchUnavailable(Exception):
    pass


search_owner: ContextVar[str | None] = ContextVar("search_owner", default=None)


class MemorySearchLimits:
    def __init__(self, per_guest: int = 20, global_limit: int = 150):
        self.per_guest_limit = per_guest
        self.global_limit = global_limit
        self._lock = Lock()
        self._day: date | None = None
        self._guest_counts: dict[str, int] = {}
        self._global_count = 0

    def count(self, owner: str | None) -> bool:
        if not owner:
            raise SearchUnavailable
        today = datetime.now(UTC).date()
        with self._lock:
            if self._day != today:
                self._day = today
                self._guest_counts.clear()
                self._global_count = 0
            if self._guest_counts.get(owner, 0) >= self.per_guest_limit:
                return False
            if self._global_count >= self.global_limit:
                return False
            self._guest_counts[owner] = self._guest_counts.get(owner, 0) + 1
            self._global_count += 1
            return True


class PostgresSearchLimits:
    def __init__(self, dsn: str, per_guest: int = 20, global_limit: int = 150):
        self.dsn = dsn
        self.per_guest_limit = per_guest
        self.global_limit = global_limit

    def count(self, owner: str | None) -> bool:
        if not owner:
            raise SearchUnavailable
        try:
            with psycopg.connect(self.dsn, connect_timeout=5) as conn:
                conn.execute("SELECT pg_advisory_xact_lock(%s)", (SEARCH_LOCK_KEY,))
                day = datetime.now(UTC).date()
                rows = dict(
                    conn.execute(
                        "SELECT kind, count FROM web_search_counts WHERE day = %s",
                        (day,),
                    ).fetchall()
                )
                if rows.get(f"guest:{owner}", 0) >= self.per_guest_limit:
                    return False
                if rows.get("global", 0) >= self.global_limit:
                    return False
                for kind in (f"guest:{owner}", "global"):
                    conn.execute(
                        "INSERT INTO web_search_counts (kind, day, count) VALUES (%s, %s, 1) "
                        "ON CONFLICT (kind, day) DO UPDATE SET count = web_search_counts.count + 1",
                        (kind, day),
                    )
                return True
        except psycopg.Error as error:
            raise SearchUnavailable from error


class UnavailableSearchLimits:
    def count(self, owner: str | None) -> bool:
        raise SearchUnavailable


SearchLimits = MemorySearchLimits | PostgresSearchLimits | UnavailableSearchLimits


def make_search_limits(settings) -> SearchLimits:
    if settings.database_url:
        return PostgresSearchLimits(
            settings.database_url.get_secret_value(),
            per_guest=settings.web_per_guest_daily_limit,
            global_limit=settings.web_global_daily_limit,
        )
    if os.environ.get("VERCEL"):
        return UnavailableSearchLimits()
    return MemorySearchLimits(
        per_guest=settings.web_per_guest_daily_limit,
        global_limit=settings.web_global_daily_limit,
    )
