"""Server-written record of every assistant generation, for training and evaluation (#80)."""

import json
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from hashlib import sha256
from threading import Lock
from typing import Any, Literal
from uuid import UUID

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from app.threads import MemoryThreads

SCHEMA_VERSION = 1
Outcome = Literal["completed", "cancelled", "timeout", "error"]


@dataclass(frozen=True)
class NewAttempt:
    """What is known before the model starts."""

    owner: str
    attempt_id: str
    thread_id: UUID
    parent_message_id: str | None
    assistant_message_id: str | None
    prompt_context_id: str
    input_messages: list[dict[str, Any]]
    source_refs: list[dict[str, str]]
    model: str | None
    model_revision: str | None
    prompt_revision: str
    notice_version: str | None
    trace_id: str | None


@dataclass
class VisibleReply:
    """What the student was shown, including text sent before a stop or failure."""

    text: list[str] = field(default_factory=list)
    tools: list[dict[str, Any]] = field(default_factory=list)


def digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return sha256(encoded.encode()).hexdigest()


def recorded_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the ordered inputs and their message IDs, dropping other request fields."""
    return [
        {
            "id": message.get("unstable_id"),
            "role": message.get("role"),
            "content": message.get("content"),
        }
        for message in messages
    ]


def prompt_context_id(
    thread_id: UUID,
    prompt_revision: str,
    messages: list[dict[str, Any]],
    source_refs: list[dict[str, str]],
) -> str:
    """Match only when the prompt revision, ordered inputs and sources match in one thread.

    Message IDs are left out because they name the inputs without changing them.
    """
    return digest(
        {
            "thread": str(thread_id),
            "prompt": prompt_revision,
            "messages": [[message["role"], message["content"]] for message in messages],
            "sources": source_refs,
        }
    )


def conversation_eligible(attempts: list[dict[str, Any]]) -> bool:
    """Whether a thread's attempts (oldest first) may be exported.

    Every attempt needs a recorded notice version, and the record must reach back to the start
    of the chat: earlier unrecorded turns may predate the notice.
    """
    return bool(
        attempts
        and all(attempt["notice_version"] for attempt in attempts)
        and all(message["role"] == "user" for message in attempts[0]["input_messages"])
    )


class MemoryAttempts:
    """Single-process attempt store for local development and tests."""

    def __init__(self, threads: MemoryThreads):
        self.rows: dict[tuple[str, str], dict[str, Any]] = {}
        self.lock = Lock()
        threads.on_delete.append(self._delete_thread)

    def start(self, attempt: NewAttempt, regenerated_from_message_id: str | None = None) -> int:
        with self.lock:
            key = (attempt.owner, attempt.attempt_id)
            existing = self.rows.get(key)
            source = None
            if regenerated_from_message_id is not None:
                for row in self.rows.values():
                    if (
                        row["owner"] == attempt.owner
                        and row["thread_id"] == attempt.thread_id
                        and row["assistant_message_id"] == regenerated_from_message_id
                        and row["parent_message_id"] == attempt.parent_message_id
                        and row["attempt_id"] != attempt.attempt_id
                    ):
                        source = row["attempt_id"]
            if source is None and existing:
                source = existing["regenerated_from_attempt_id"]
            tries = existing["tries"] + 1 if existing else 1
            self.rows[key] = {
                **deepcopy(asdict(attempt)),
                "schema_version": SCHEMA_VERSION,
                "regenerated_from_attempt_id": source,
                "reply": "",
                "reply_tools": [],
                "status": "running",
                "tries": tries,
                "created_at": existing["created_at"] if existing else datetime.now(UTC),
                "finished_at": None,
            }
            return tries

    def finish(
        self, owner: str, attempt_id: str, tries: int, status: Outcome, reply: VisibleReply
    ) -> None:
        with self.lock:
            row = self.rows.get((owner, attempt_id))
            if row is not None and row["tries"] == tries:
                row.update(
                    status=status,
                    reply="".join(reply.text),
                    reply_tools=deepcopy(reply.tools),
                    finished_at=datetime.now(UTC),
                )

    def list(self, owner: str, thread_id: UUID) -> list[dict[str, Any]]:
        with self.lock:
            return [
                deepcopy(row)
                for row in self.rows.values()
                if row["owner"] == owner and row["thread_id"] == thread_id
            ]

    def _delete_thread(self, thread_id: UUID) -> None:
        with self.lock:
            self.rows = {
                key: row for key, row in self.rows.items() if row["thread_id"] != thread_id
            }


class PostgresAttempts:
    """Neon/Postgres attempt store shared by every backend instance."""

    def __init__(self, dsn: str):
        self.dsn = dsn

    def connect(self):
        return psycopg.connect(self.dsn, row_factory=dict_row, connect_timeout=5)

    def start(self, attempt: NewAttempt, regenerated_from_message_id: str | None = None) -> int:
        """Insert a running attempt, or restart the same row for a retry; returns the try."""
        values = {
            **asdict(attempt),
            "schema_version": SCHEMA_VERSION,
            "input_messages": Jsonb(attempt.input_messages),
            "source_refs": Jsonb(attempt.source_refs),
            "regenerated_from_message_id": regenerated_from_message_id,
        }
        with self.connect() as conn:
            row = conn.execute(
                "INSERT INTO chat_attempts AS saved (owner, attempt_id, schema_version, "
                "thread_id, parent_message_id, assistant_message_id, "
                "regenerated_from_attempt_id, prompt_context_id, input_messages, source_refs, "
                "model, model_revision, prompt_revision, notice_version, trace_id) "
                "VALUES (%(owner)s, %(attempt_id)s, %(schema_version)s, %(thread_id)s, "
                "%(parent_message_id)s, %(assistant_message_id)s, "
                # The browser names the replaced message; only its own attempt can be linked.
                "(SELECT attempt_id FROM chat_attempts WHERE owner = %(owner)s "
                "AND thread_id = %(thread_id)s "
                "AND assistant_message_id = %(regenerated_from_message_id)s "
                "AND parent_message_id IS NOT DISTINCT FROM %(parent_message_id)s "
                "AND attempt_id <> %(attempt_id)s ORDER BY created_at DESC LIMIT 1), "
                "%(prompt_context_id)s, %(input_messages)s, %(source_refs)s, %(model)s, "
                "%(model_revision)s, %(prompt_revision)s, %(notice_version)s, %(trace_id)s) "
                "ON CONFLICT (owner, attempt_id) DO UPDATE SET "
                "schema_version = EXCLUDED.schema_version, thread_id = EXCLUDED.thread_id, "
                "parent_message_id = EXCLUDED.parent_message_id, "
                "assistant_message_id = EXCLUDED.assistant_message_id, "
                "regenerated_from_attempt_id = COALESCE("
                "EXCLUDED.regenerated_from_attempt_id, saved.regenerated_from_attempt_id), "
                "prompt_context_id = EXCLUDED.prompt_context_id, "
                "input_messages = EXCLUDED.input_messages, source_refs = EXCLUDED.source_refs, "
                "model = EXCLUDED.model, model_revision = EXCLUDED.model_revision, "
                "prompt_revision = EXCLUDED.prompt_revision, "
                "notice_version = EXCLUDED.notice_version, trace_id = EXCLUDED.trace_id, "
                "reply = '', reply_tools = '[]'::jsonb, status = 'running', "
                "tries = saved.tries + 1, finished_at = NULL RETURNING tries",
                values,
            ).fetchone()
            return row["tries"]

    def finish(
        self, owner: str, attempt_id: str, tries: int, status: Outcome, reply: VisibleReply
    ) -> None:
        with self.connect() as conn:
            # A late write from an earlier try must not overwrite the retry that replaced it.
            conn.execute(
                "UPDATE chat_attempts SET status = %s, reply = %s, reply_tools = %s, "
                "finished_at = now() WHERE owner = %s AND attempt_id = %s AND tries = %s",
                (status, "".join(reply.text), Jsonb(reply.tools), owner, attempt_id, tries),
            )

    def list(self, owner: str, thread_id: UUID) -> list[dict[str, Any]]:
        """A thread's attempts, oldest first."""
        with self.connect() as conn:
            return conn.execute(
                "SELECT * FROM chat_attempts WHERE owner = %s AND thread_id = %s "
                "ORDER BY created_at, attempt_id",
                (owner, thread_id),
            ).fetchall()


AttemptStore = MemoryAttempts | PostgresAttempts
