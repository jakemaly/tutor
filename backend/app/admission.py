"""Shared admission control: daily reply allowance and concurrent generation slots."""

from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from threading import Lock
from typing import Literal

import psycopg
from psycopg.rows import dict_row

# One app-wide advisory lock serializes admissions across every backend instance.
ADMISSION_LOCK_KEY = 84_000_001
# A finished request may be retried with the same ID this many times in total.
MAX_ATTEMPTS = 3
# Extra lease time beyond the runtime bound before a dead worker's slot is reclaimed.
LEASE_GRACE_S = 30
DAILY_SPEND_LIMIT_UNITS = 5_000_000
TOTAL_SPEND_LIMIT_UNITS = 150_000_000
DEFAULT_RESERVATION_UNITS = 10_000
DEFAULT_SESSION_DAILY_LIMIT = 1000


class AdmissionUnavailable(Exception):
    """Admission storage could not be reached, so no new generation may start."""


@dataclass(frozen=True)
class Decision:
    admitted: bool
    reason: (
        Literal[
            "daily_limit",
            "concurrent_limit",
            "duplicate_request",
            "spend_daily_limit",
            "spend_total_limit",
        ]
        | None
    ) = None
    limit: int | None = None
    reset_at: datetime | None = None


ADMITTED = Decision(admitted=True)


def next_utc_midnight(day: date) -> datetime:
    return datetime.combine(day + timedelta(days=1), time.min, tzinfo=UTC)


def decide(
    *,
    existing: dict | None,
    now: datetime,
    used_today: int,
    owner_active: int,
    total_active: int,
    daily_limit: int,
    max_concurrent: int,
) -> Decision:
    """Apply the admission rules to a consistent snapshot of the admission table."""
    if existing is not None:
        # The original generation is still running; a retry would be a second active reply.
        if existing["status"] == "active":
            return Decision(admitted=False, reason="concurrent_limit")
        if existing["attempts"] >= MAX_ATTEMPTS:
            return Decision(admitted=False, reason="duplicate_request")
    elif used_today >= daily_limit:
        return Decision(
            admitted=False,
            reason="daily_limit",
            limit=daily_limit,
            reset_at=next_utc_midnight(now.date()),
        )
    if owner_active >= 1 or total_active >= max_concurrent:
        return Decision(admitted=False, reason="concurrent_limit")
    return ADMITTED


class MemoryAdmissions:
    """Single-process admission store for local development and tests."""

    def __init__(
        self,
        daily_limit: int,
        max_concurrent: int,
        lease_s: float,
        *,
        reservation_units: int = DEFAULT_RESERVATION_UNITS,
        session_daily_limit: int = DEFAULT_SESSION_DAILY_LIMIT,
    ):
        if not 0 < reservation_units <= DAILY_SPEND_LIMIT_UNITS or session_daily_limit < 1:
            raise ValueError("Invalid admission limits")
        self.reservation_units = reservation_units
        self.session_daily_limit = session_daily_limit
        self.spend: dict[date, int] = {}
        self.mints: dict[date, int] = {}
        self.daily_limit = daily_limit
        self.max_concurrent = max_concurrent
        self.lease_s = lease_s
        self.rows: dict[tuple[str, str], dict] = {}
        self.lock = Lock()

    def admit(self, owner: str, request_id: str, attempt: str | None = None) -> Decision:
        with self.lock:
            now = datetime.now(UTC)
            for row in self.rows.values():
                if row["status"] == "active" and row["lease_expires_at"] < now:
                    row["status"] = "finished"
            existing = self.rows.get((owner, request_id))
            active = [row for row in self.rows.values() if row["status"] == "active"]
            decision = decide(
                existing=existing,
                now=now,
                used_today=sum(
                    1
                    for row in self.rows.values()
                    if row["owner"] == owner and row["day"] == now.date()
                ),
                owner_active=sum(1 for row in active if row["owner"] == owner),
                total_active=len(active),
                daily_limit=self.daily_limit,
                max_concurrent=self.max_concurrent,
            )
            if decision.admitted:
                lease = now + timedelta(seconds=self.lease_s)
                if existing is None:
                    self.rows[(owner, request_id)] = {
                        "owner": owner,
                        "attempt_id": attempt,
                        "spend_reserved": False,
                        "day": now.date(),
                        "status": "active",
                        "attempts": 1,
                        "lease_expires_at": lease,
                    }
                else:
                    existing.update(
                        status="active",
                        attempt_id=attempt,
                        spend_reserved=False,
                        attempts=existing["attempts"] + 1,
                        lease_expires_at=lease,
                    )
            return decision

    def reserve(self, owner: str, request_id: str, attempt: str | None = None) -> Decision:
        with self.lock:
            now = datetime.now(UTC)
            row = self.rows.get((owner, request_id))
            if (
                row is None
                or row["attempt_id"] != attempt
                or row["status"] != "active"
                or row["lease_expires_at"] < now
            ):
                return Decision(admitted=False, reason="concurrent_limit")
            if row["spend_reserved"]:
                return ADMITTED
            if sum(self.spend.values()) + self.reservation_units > TOTAL_SPEND_LIMIT_UNITS:
                return Decision(admitted=False, reason="spend_total_limit")
            if self.spend.get(now.date(), 0) + self.reservation_units > DAILY_SPEND_LIMIT_UNITS:
                return Decision(
                    admitted=False,
                    reason="spend_daily_limit",
                    reset_at=next_utc_midnight(now.date()),
                )
            self.spend[now.date()] = self.spend.get(now.date(), 0) + self.reservation_units
            row["spend_reserved"] = True
            return ADMITTED

    def mint_session(self) -> bool:
        with self.lock:
            day = datetime.now(UTC).date()
            count = self.mints.get(day, 0)
            if count >= self.session_daily_limit:
                return False
            self.mints[day] = count + 1
            return True

    def release(self, owner: str, request_id: str, attempt: str | None = None) -> None:
        with self.lock:
            row = self.rows.get((owner, request_id))
            if row is not None and row["attempt_id"] == attempt and row["status"] == "active":
                row["status"] = "finished"

    def discard(self, owner: str, request_id: str, attempt: str | None = None) -> None:
        with self.lock:
            row = self.rows.get((owner, request_id))
            if row is None or row["attempt_id"] != attempt or row["status"] != "active":
                return
            if row["attempts"] > 1:
                # A retry of a counted request keeps the original admission.
                row.update(status="finished", attempts=row["attempts"] - 1)
            else:
                del self.rows[(owner, request_id)]


class PostgresAdmissions:
    """Neon/Postgres admission store shared by every backend instance."""

    def __init__(
        self,
        dsn: str,
        daily_limit: int,
        max_concurrent: int,
        lease_s: float,
        *,
        reservation_units: int = DEFAULT_RESERVATION_UNITS,
        session_daily_limit: int = DEFAULT_SESSION_DAILY_LIMIT,
    ):
        if not 0 < reservation_units <= DAILY_SPEND_LIMIT_UNITS or session_daily_limit < 1:
            raise ValueError("Invalid admission limits")
        self.reservation_units = reservation_units
        self.session_daily_limit = session_daily_limit
        self.dsn = dsn
        self.daily_limit = daily_limit
        self.max_concurrent = max_concurrent
        self.lease_s = lease_s

    def connect(self):
        return psycopg.connect(self.dsn, row_factory=dict_row, connect_timeout=5)

    def admit(self, owner: str, request_id: str, attempt: str | None = None) -> Decision:
        try:
            with self.connect() as conn:
                conn.execute("SELECT pg_advisory_xact_lock(%s)", (ADMISSION_LOCK_KEY,))
                # Reclaim slots from workers that died without releasing them.
                conn.execute(
                    "UPDATE chat_admissions SET status = 'finished' "
                    "WHERE status = 'active' AND lease_expires_at < now()"
                )
                now = conn.execute("SELECT now() AS now").fetchone()["now"].astimezone(UTC)
                existing = conn.execute(
                    "SELECT status, attempts FROM chat_admissions "
                    "WHERE owner = %s AND request_id = %s",
                    (owner, request_id),
                ).fetchone()
                counts = conn.execute(
                    "SELECT "
                    "count(*) FILTER (WHERE owner = %(owner)s AND day = %(day)s) AS used_today, "
                    "count(*) FILTER (WHERE owner = %(owner)s AND status = 'active') "
                    "AS owner_active, "
                    "count(*) FILTER (WHERE status = 'active') AS total_active "
                    "FROM chat_admissions "
                    "WHERE (owner = %(owner)s AND day = %(day)s) OR status = 'active'",
                    {"owner": owner, "day": now.date()},
                ).fetchone()
                decision = decide(
                    existing=existing,
                    now=now,
                    daily_limit=self.daily_limit,
                    max_concurrent=self.max_concurrent,
                    **counts,
                )
                if decision.admitted:
                    conn.execute(
                        "INSERT INTO chat_admissions "
                        "(owner, request_id, day, status, attempts, lease_expires_at, attempt_id) "
                        "VALUES (%s, %s, %s, 'active', 1, now() + make_interval(secs => %s), %s) "
                        "ON CONFLICT (owner, request_id) DO UPDATE SET status = 'active', "
                        "attempts = chat_admissions.attempts + 1, "
                        "lease_expires_at = EXCLUDED.lease_expires_at, "
                        "attempt_id = EXCLUDED.attempt_id, spend_reserved = false",
                        (owner, request_id, now.date(), self.lease_s, attempt),
                    )
                return decision
        except psycopg.Error as error:
            raise AdmissionUnavailable from error

    def reserve(self, owner: str, request_id: str, attempt: str | None = None) -> Decision:
        try:
            with self.connect() as conn:
                conn.execute("SELECT pg_advisory_xact_lock(%s)", (ADMISSION_LOCK_KEY,))
                now = (
                    conn.execute("SELECT clock_timestamp() AS now")
                    .fetchone()["now"]
                    .astimezone(UTC)
                )
                row = conn.execute(
                    "SELECT spend_reserved FROM chat_admissions "
                    "WHERE owner = %s AND request_id = %s AND status = 'active' "
                    "AND attempt_id IS NOT DISTINCT FROM %s "
                    "AND lease_expires_at >= %s FOR UPDATE",
                    (owner, request_id, attempt, now),
                ).fetchone()
                if row is None:
                    return Decision(admitted=False, reason="concurrent_limit")
                if row["spend_reserved"]:
                    return ADMITTED
                spend = conn.execute(
                    "SELECT COALESCE(sum(units), 0) AS total, "
                    "COALESCE(sum(units) FILTER (WHERE day = %s), 0) AS today "
                    "FROM chat_spend_days",
                    (now.date(),),
                ).fetchone()
                if spend["total"] + self.reservation_units > TOTAL_SPEND_LIMIT_UNITS:
                    return Decision(admitted=False, reason="spend_total_limit")
                if spend["today"] + self.reservation_units > DAILY_SPEND_LIMIT_UNITS:
                    return Decision(
                        admitted=False,
                        reason="spend_daily_limit",
                        reset_at=next_utc_midnight(now.date()),
                    )
                conn.execute(
                    "INSERT INTO chat_spend_days (day, units) VALUES (%s, %s) "
                    "ON CONFLICT (day) DO UPDATE SET "
                    "units = chat_spend_days.units + EXCLUDED.units",
                    (now.date(), self.reservation_units),
                )
                conn.execute(
                    "UPDATE chat_admissions SET spend_reserved = true "
                    "WHERE owner = %s AND request_id = %s",
                    (owner, request_id),
                )
                return ADMITTED
        except psycopg.Error as error:
            raise AdmissionUnavailable from error

    def mint_session(self) -> bool:
        try:
            with self.connect() as conn:
                conn.execute("SELECT pg_advisory_xact_lock(%s)", (ADMISSION_LOCK_KEY,))
                day = conn.execute("SELECT (now() AT TIME ZONE 'UTC')::date AS day").fetchone()[
                    "day"
                ]
                row = conn.execute(
                    "SELECT count FROM guest_session_mints WHERE day = %s", (day,)
                ).fetchone()
                if row and row["count"] >= self.session_daily_limit:
                    return False
                conn.execute(
                    "INSERT INTO guest_session_mints (day, count) VALUES (%s, 1) "
                    "ON CONFLICT (day) DO UPDATE SET count = guest_session_mints.count + 1",
                    (day,),
                )
                return True
        except psycopg.Error as error:
            raise AdmissionUnavailable from error

    def release(self, owner: str, request_id: str, attempt: str | None = None) -> None:
        with self.connect() as conn:
            conn.execute(
                "UPDATE chat_admissions SET status = 'finished' "
                "WHERE owner = %s AND request_id = %s AND status = 'active' "
                "AND attempt_id IS NOT DISTINCT FROM %s",
                (owner, request_id, attempt),
            )

    def discard(self, owner: str, request_id: str, attempt: str | None = None) -> None:
        with self.connect() as conn:
            conn.execute(
                "DELETE FROM chat_admissions WHERE owner = %s AND request_id = %s AND attempts = 1 "
                "AND status = 'active' AND attempt_id IS NOT DISTINCT FROM %s",
                (owner, request_id, attempt),
            )
            conn.execute(
                "UPDATE chat_admissions SET status = 'finished', attempts = attempts - 1 "
                "WHERE owner = %s AND request_id = %s AND status = 'active' "
                "AND attempt_id IS NOT DISTINCT FROM %s",
                (owner, request_id, attempt),
            )


class UnavailableAdmissions:
    """Fail closed on multi-instance deployments that have no shared admission storage."""

    def admit(self, owner: str, request_id: str, attempt: str | None = None) -> Decision:
        raise AdmissionUnavailable

    def reserve(self, owner: str, request_id: str, attempt: str | None = None) -> Decision:
        raise AdmissionUnavailable

    def mint_session(self) -> bool:
        raise AdmissionUnavailable

    def release(self, owner: str, request_id: str, attempt: str | None = None) -> None:
        pass

    def discard(self, owner: str, request_id: str, attempt: str | None = None) -> None:
        pass


AdmissionStore = MemoryAdmissions | PostgresAdmissions | UnavailableAdmissions
