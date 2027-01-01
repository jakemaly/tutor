from copy import deepcopy
from datetime import UTC, datetime, timedelta

from fastapi import HTTPException
from psycopg.types.json import Jsonb

from app.threads import HistoryChange, HistoryItem, history_edit


def replayable(turn):
    if turn and turn["status"] == "completed":
        return bytes(turn["stream"])
    if turn and turn["status"] == "active" and turn["expires_at"] > datetime.now(UTC):
        raise HTTPException(409, "This reply is already running.")
    return None


def merge_history(row, turn, attempt, items):
    if (
        not turn
        or turn["status"] != "active"
        or turn["attempt_id"] != attempt
        or turn["expires_at"] <= datetime.now(UTC)
    ):
        raise RuntimeError("Turn is no longer active")
    head = row["history"].get("headId")
    saved = {item["message"]["id"] for item in row["history"]["messages"]}
    for item in items:
        if item["message"]["role"] == "assistant" or item["message"]["id"] not in saved:
            row.update(
                history_edit(HistoryChange(operation="append", item=HistoryItem(**item)))(row)
            )
    if head and head not in {turn["base_head"], *(item["message"]["id"] for item in items)}:
        row["history"]["headId"] = head
    return row


class MemoryTurns:
    def __init__(self, threads, lease_s):
        self.threads = threads
        self.lease_s = lease_s

    def begin(self, owner, request_id, thread, attempt):
        with self.threads.lock:
            row = self.threads._require(owner, thread)
            replay = replayable(row["turns"].get(request_id))
            if replay is None:
                row["turns"][request_id] = {
                    "attempt_id": attempt,
                    "base_head": row["history"].get("headId"),
                    "status": "active",
                    "expires_at": datetime.now(UTC) + timedelta(seconds=self.lease_s),
                }
            return replay

    def save(self, owner, request_id, thread, attempt, items, stream=None):
        with self.threads.lock:
            row = self.threads._require(owner, thread)
            turn = row["turns"].get(request_id)
            row.update(merge_history(deepcopy(row), turn, attempt, items))
            if stream is not None:
                row["turns"][request_id] = {**turn, "status": "completed", "stream": stream}

    def interrupt(self, owner, request_id, thread, attempt, delete=False):
        with self.threads.lock:
            turns = self.threads.rows.get(thread, {}).get("turns", {})
            turn = turns.get(request_id)
            if turn and turn["status"] == "active" and turn["attempt_id"] == attempt:
                turn["status"] = "interrupted"
                if delete:
                    del turns[request_id]


class PostgresTurns:
    def __init__(self, threads, lease_s):
        self.threads = threads
        self.lease_s = lease_s

    def _turn(self, conn, owner, request_id):
        return conn.execute(
            "SELECT * FROM chat_turns WHERE owner = %s AND request_id = %s", (owner, request_id)
        ).fetchone()

    def begin(self, owner, request_id, thread, attempt):
        with self.threads.connect() as conn:
            row = self.threads._select(conn, owner, thread, lock=True)
            replay = replayable(self._turn(conn, owner, request_id))
            if replay is None:
                conn.execute(
                    "INSERT INTO chat_turns (owner, request_id, thread_id, fingerprint, status, "
                    "expires_at, attempt_id, base_head) "
                    "VALUES (%s, %s, %s, %s, 'active', %s, %s, %s) "
                    "ON CONFLICT (owner, request_id) DO UPDATE SET status = 'active', "
                    "expires_at = EXCLUDED.expires_at, attempt_id = EXCLUDED.attempt_id, "
                    "base_head = EXCLUDED.base_head",
                    (
                        owner,
                        request_id,
                        thread,
                        request_id,
                        datetime.now(UTC) + timedelta(seconds=self.lease_s),
                        attempt,
                        row["history"].get("headId"),
                    ),
                )
            return replay

    def save(self, owner, request_id, thread, attempt, items, stream=None):
        with self.threads.connect() as conn:
            row = self.threads._select(conn, owner, thread, lock=True)
            merge_history(row, self._turn(conn, owner, request_id), attempt, items)
            conn.execute(
                "UPDATE tutor_threads SET history = %s, last_message_at = %s "
                "WHERE owner = %s AND id = %s",
                (Jsonb(row["history"]), row["last_message_at"], owner, thread),
            )
            if stream is not None:
                conn.execute(
                    "UPDATE chat_turns SET status = 'completed', stream = %s "
                    "WHERE owner = %s AND request_id = %s",
                    (stream, owner, request_id),
                )

    def interrupt(self, owner, request_id, thread, attempt, delete=False):
        action = (
            "DELETE FROM chat_turns" if delete else "UPDATE chat_turns SET status = 'interrupted'"
        )
        with self.threads.connect() as conn:
            conn.execute(
                action + " WHERE owner = %s AND request_id = %s AND status = 'active' "
                "AND attempt_id = %s",
                (owner, request_id, attempt),
            )
