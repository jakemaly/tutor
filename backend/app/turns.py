from copy import deepcopy
from datetime import UTC, datetime, timedelta
from threading import Lock

import psycopg
from fastapi import HTTPException
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from app.threads import HistoryChange, HistoryItem, history_edit


def merge_history(row, items, preserve_head=False):
    original_head = row["history"].get("headId")
    for item in items:
        if item["message"]["role"] == "user" and any(
            saved["message"]["id"] == item["message"]["id"] for saved in row["history"]["messages"]
        ):
            continue
        row.update(history_edit(HistoryChange(operation="append", item=HistoryItem(**item)))(row))
    if (
        preserve_head
        and original_head
        and original_head not in {item["message"]["id"] for item in items}
    ):
        row["history"]["headId"] = original_head
    return row


def check(row, fingerprint):
    if row["fingerprint"] != fingerprint:
        raise HTTPException(409, "Request ID was already used with a different payload.")
    if row["status"] == "completed":
        return bytes(row["stream"])
    if row["status"] == "active" and row["expires_at"] > datetime.now(UTC):
        raise HTTPException(409, "This reply is already running.")
    return None


def active(row, attempt):
    return (
        row["status"] == "active"
        and row.get("attempt_id", row.get("attempt")) == attempt
        and row["expires_at"] > datetime.now(UTC)
    )


class MemoryTurns:
    def __init__(self, threads, lease_s):
        self.threads = threads
        self.lease_s = lease_s
        self.rows = {}
        self.lock = Lock()
        threads.turns = self

    def begin(self, owner, request_id, thread, fingerprint, attempt=None):
        with self.lock, self.threads.lock:
            thread_row = self.threads._require(owner, thread)
            head = thread_row["history"].get("headId")
            row = self.rows.get((owner, request_id))
            if row:
                replay = check(row, fingerprint)
                if replay is not None:
                    return replay
                row.update(
                    status="active",
                    attempt=attempt,
                    base_head=head,
                    expires_at=datetime.now(UTC) + timedelta(seconds=self.lease_s),
                )
                return None
            self.rows[owner, request_id] = {
                "thread": thread,
                "fingerprint": fingerprint,
                "attempt": attempt,
                "base_head": head,
                "status": "active",
                "expires_at": datetime.now(UTC) + timedelta(seconds=self.lease_s),
            }
            return None

    def finish(self, owner, request_id, stream, items, attempt=None):
        with self.lock, self.threads.lock:
            turn = self.rows[owner, request_id]
            if not active(turn, attempt):
                raise RuntimeError("Turn is no longer active")
            row = self.threads._require(owner, turn["thread"])
            updated = merge_history(deepcopy(row), items, preserve_head=True)
            row.update(updated)
            turn.update(status="completed", stream=stream)

    def prepare(self, owner, request_id, items, attempt=None):
        with self.lock, self.threads.lock:
            turn = self.rows[owner, request_id]
            if not active(turn, attempt):
                raise RuntimeError("Turn is no longer active")
            row = self.threads._require(owner, turn["thread"])
            head = row["history"].get("headId")
            updated = merge_history(deepcopy(row), items)
            if head != turn["base_head"]:
                updated["history"]["headId"] = head
            row.update(updated)

    def interrupt(self, owner, request_id, attempt=None, delete=False):
        with self.lock:
            row = self.rows.get((owner, request_id))
            if row and row["status"] == "active" and row["attempt"] == attempt:
                if delete:
                    del self.rows[owner, request_id]
                else:
                    row["status"] = "interrupted"


class PostgresTurns:
    def __init__(self, dsn, lease_s):
        self.dsn = dsn
        self.lease_s = lease_s

    def connect(self):
        return psycopg.connect(self.dsn, row_factory=dict_row, connect_timeout=5)

    def begin(self, owner, request_id, thread, fingerprint, attempt=None):
        with self.connect() as conn:
            inserted = conn.execute(
                "INSERT INTO chat_turns "
                "(owner, request_id, thread_id, fingerprint, status, expires_at, attempt_id) "
                "VALUES (%s, %s, %s, %s, 'active', %s, %s) "
                "ON CONFLICT DO NOTHING RETURNING request_id",
                (
                    owner,
                    request_id,
                    thread,
                    fingerprint,
                    datetime.now(UTC) + timedelta(seconds=self.lease_s),
                    attempt,
                ),
            ).fetchone()
            if inserted:
                self.set_head(conn, owner, request_id, thread)
                return None
            row = conn.execute(
                "SELECT * FROM chat_turns WHERE owner = %s AND request_id = %s FOR UPDATE",
                (owner, request_id),
            ).fetchone()
            replay = check(row, fingerprint)
            if replay is not None:
                return replay
            conn.execute(
                "UPDATE chat_turns SET status = 'active', expires_at = %s, attempt_id = %s "
                "WHERE owner = %s AND request_id = %s",
                (datetime.now(UTC) + timedelta(seconds=self.lease_s), attempt, owner, request_id),
            )
            self.set_head(conn, owner, request_id, thread)
            return None

    def set_head(self, conn, owner, request_id, thread):
        row = conn.execute(
            "SELECT history FROM tutor_threads WHERE owner = %s AND id = %s FOR UPDATE",
            (owner, thread),
        ).fetchone()
        if row is None:
            raise HTTPException(404, "Thread not found.")
        conn.execute(
            "UPDATE chat_turns SET base_head = %s WHERE owner = %s AND request_id = %s",
            (row["history"].get("headId"), owner, request_id),
        )

    def finish(self, owner, request_id, stream, items, attempt=None):
        with self.connect() as conn:
            turn = conn.execute(
                "SELECT * FROM chat_turns WHERE owner = %s AND request_id = %s FOR UPDATE",
                (owner, request_id),
            ).fetchone()
            if not turn or not active(turn, attempt):
                raise RuntimeError("Turn is no longer active")
            row = conn.execute(
                "SELECT * FROM tutor_threads WHERE owner = %s AND id = %s FOR UPDATE",
                (owner, turn["thread_id"]),
            ).fetchone()
            if row is None:
                raise HTTPException(404, "Thread not found.")
            merge_history(row, items, preserve_head=True)
            conn.execute(
                "UPDATE tutor_threads SET history = %s, last_message_at = %s "
                "WHERE owner = %s AND id = %s",
                (Jsonb(row["history"]), row["last_message_at"], owner, turn["thread_id"]),
            )
            conn.execute(
                "UPDATE chat_turns SET status = 'completed', stream = %s "
                "WHERE owner = %s AND request_id = %s",
                (stream, owner, request_id),
            )

    def prepare(self, owner, request_id, items, attempt=None):
        with self.connect() as conn:
            turn = conn.execute(
                "SELECT * FROM chat_turns WHERE owner = %s AND request_id = %s FOR UPDATE",
                (owner, request_id),
            ).fetchone()
            if not turn or not active(turn, attempt):
                raise RuntimeError("Turn is no longer active")
            row = conn.execute(
                "SELECT * FROM tutor_threads WHERE owner = %s AND id = %s FOR UPDATE",
                (owner, turn["thread_id"]),
            ).fetchone()
            if row is None:
                raise HTTPException(404, "Thread not found.")
            head = row["history"].get("headId")
            merge_history(row, items)
            if head != turn["base_head"]:
                row["history"]["headId"] = head
            conn.execute(
                "UPDATE tutor_threads SET history = %s, last_message_at = %s "
                "WHERE owner = %s AND id = %s",
                (Jsonb(row["history"]), row["last_message_at"], owner, turn["thread_id"]),
            )

    def interrupt(self, owner, request_id, attempt=None, delete=False):
        with self.connect() as conn:
            action = (
                "DELETE FROM chat_turns"
                if delete
                else "UPDATE chat_turns SET status = 'interrupted'"
            )
            conn.execute(
                action + " WHERE owner = %s AND request_id = %s AND status = 'active' "
                "AND attempt_id IS NOT DISTINCT FROM %s",
                (owner, request_id, attempt),
            )
