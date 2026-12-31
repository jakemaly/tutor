from collections.abc import Callable
from copy import deepcopy
from datetime import UTC, datetime
from threading import Lock
from typing import Annotated, Any, Literal
from uuid import UUID, uuid4

import psycopg
from fastapi import APIRouter, Depends, HTTPException
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from pydantic import BaseModel, ConfigDict, Field

from app.guest import guest_owner

Owner = Annotated[str, Depends(guest_owner)]


class NewThread(BaseModel):
    id: str = Field(min_length=1, max_length=128)


class ThreadChange(BaseModel):
    title: str | None = Field(default=None, max_length=300)
    status: Literal["regular", "archived"] | None = None
    title_if_empty: bool = False


class HistoryItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    parentId: str | None
    message: dict[str, Any]

    @property
    def id(self) -> str:
        value = self.message.get("id")
        if not isinstance(value, str) or not value:
            raise HTTPException(422, "A message ID is required.")
        return value


class HistoryChange(BaseModel):
    operation: Literal["append", "update", "delete"]
    item: HistoryItem | None = None
    ids: list[str] = Field(default_factory=list)


class MemoryThreads:
    def __init__(self):
        self.rows = {}
        self.lock = Lock()
        self.turns = None

    def claim_legacy(self, owner):
        return "unlisted"

    def list(self, owner):
        with self.lock:
            return [deepcopy(row) for row in self.rows.values() if row["owner"] == owner]

    def create(self, owner, draft):
        with self.lock:
            for row in self.rows.values():
                if row["owner"] == owner and row["draft"] == draft:
                    return row["id"]
            thread = uuid4()
            self.rows[thread] = {
                "id": thread,
                "owner": owner,
                "draft": draft,
                "title": None,
                "status": "regular",
                "history": {"messages": []},
                "last_message_at": datetime.now(UTC),
            }
            return thread

    def get(self, owner, thread):
        with self.lock:
            return deepcopy(self._require(owner, thread))

    def change(self, owner, thread, edit):
        with self.lock:
            self._require(owner, thread).update(edit(deepcopy(self.rows[thread])))

    def delete(self, owner, thread):
        if self.turns is None:
            with self.lock:
                self._require(owner, thread)
                del self.rows[thread]
            return
        with self.turns.lock, self.lock:
            self._require(owner, thread)
            del self.rows[thread]
            for key in [key for key, turn in self.turns.rows.items() if turn["thread"] == thread]:
                del self.turns.rows[key]

    def _require(self, owner, thread):
        row = self.rows.get(thread)
        if row is None or row["owner"] != owner:
            raise HTTPException(404, "Thread not found.")
        return row


class PostgresThreads:
    def __init__(self, dsn: str):
        self.dsn = dsn

    def connect(self):
        return psycopg.connect(self.dsn, row_factory=dict_row, connect_timeout=5)

    def claim_legacy(self, owner):
        with self.connect() as conn:
            claimed = conn.execute(
                "UPDATE legacy_guest_owners SET claimed_at = COALESCE(claimed_at, now()) "
                "WHERE owner = %s AND (claimed_at IS NULL OR "
                "claimed_at > now() - interval '2 minutes') RETURNING owner",
                (owner,),
            ).fetchone()
            if claimed:
                return "claimed"
            exists = conn.execute(
                "SELECT 1 FROM legacy_guest_owners WHERE owner = %s", (owner,)
            ).fetchone()
            return "expired" if exists else "unlisted"

    def list(self, owner):
        with self.connect() as conn:
            return conn.execute(
                "SELECT id, title, status, last_message_at FROM tutor_threads WHERE owner = %s",
                (owner,),
            ).fetchall()

    def create(self, owner, draft):
        with self.connect() as conn:
            row = conn.execute(
                "INSERT INTO tutor_threads (id, owner, draft, last_message_at) "
                "VALUES (%s, %s, %s, now()) "
                "ON CONFLICT (owner, draft) DO UPDATE SET draft = EXCLUDED.draft RETURNING id",
                (uuid4(), owner, draft),
            ).fetchone()
            return row["id"]

    def get(self, owner, thread):
        with self.connect() as conn:
            return self._select(conn, owner, thread)

    def change(self, owner, thread, edit):
        with self.connect() as conn:
            # Lock this thread while mutating its history so overlapping message writes don't race.
            row = self._select(conn, owner, thread, lock=True)
            row.update(edit(row))
            conn.execute(
                "UPDATE tutor_threads SET title = %s, status = %s, history = %s, "
                "last_message_at = %s WHERE owner = %s AND id = %s",
                (
                    row["title"],
                    row["status"],
                    Jsonb(row["history"]),
                    row["last_message_at"],
                    owner,
                    thread,
                ),
            )

    def delete(self, owner, thread):
        with self.connect() as conn:
            if not conn.execute(
                "DELETE FROM tutor_threads WHERE owner = %s AND id = %s", (owner, thread)
            ).rowcount:
                raise HTTPException(404, "Thread not found.")

    @staticmethod
    def _select(conn, owner, thread, *, lock=False):
        sql = "SELECT * FROM tutor_threads WHERE owner = %s AND id = %s"
        row = conn.execute(sql + (" FOR UPDATE" if lock else ""), (owner, thread)).fetchone()
        if row is None:
            raise HTTPException(404, "Thread not found.")
        return row


def thread_routes(store: MemoryThreads | PostgresThreads) -> APIRouter:
    router = APIRouter(prefix="/api")

    def metadata(row):
        result = {"remoteId": str(row["id"]), "status": row["status"]}
        if row["title"] is not None:
            result["title"] = row["title"]
        if row["last_message_at"] is not None:
            result["lastMessageAt"] = row["last_message_at"].isoformat()
        return result

    @router.get("/session", status_code=204)
    def session(owner: Owner):
        return None

    @router.get("/threads")
    def list_threads(owner: Owner):
        rows = sorted(
            store.list(owner),
            key=lambda row: row["last_message_at"] or datetime.min.replace(tzinfo=UTC),
            reverse=True,
        )
        return {"threads": [metadata(row) for row in rows]}

    @router.post("/threads", status_code=201)
    def create_thread(body: NewThread, owner: Owner):
        return {"remoteId": str(store.create(owner, body.id))}

    @router.get("/threads/{thread}")
    def get_thread(thread: UUID, owner: Owner):
        return metadata(store.get(owner, thread))

    @router.patch("/threads/{thread}", status_code=204)
    def change_thread(thread: UUID, body: ThreadChange, owner: Owner):
        def edit(row):
            values = body.model_dump(exclude_none=True, exclude={"title_if_empty"})
            if body.title_if_empty and row["title"]:
                values.pop("title", None)
            return values

        store.change(owner, thread, edit)

    @router.delete("/threads/{thread}", status_code=204)
    def delete_thread(thread: UUID, owner: Owner):
        store.delete(owner, thread)

    @router.get("/threads/{thread}/history")
    def read_history(thread: UUID, owner: Owner):
        return store.get(owner, thread)["history"]

    @router.patch("/threads/{thread}/history", status_code=204)
    def change_history(thread: UUID, body: HistoryChange, owner: Owner):
        store.change(owner, thread, history_edit(body))

    return router


def history_edit(change: HistoryChange) -> Callable:
    if change.operation != "delete" and change.item is None:
        raise HTTPException(422, "A message is required.")
    message_id = change.item.id if change.item and change.operation != "delete" else None

    def edit(row):
        history = row["history"]
        messages = history["messages"]
        if change.operation == "delete":
            deleted = set(change.ids)
            history["messages"] = [
                item for item in messages if item["message"]["id"] not in deleted
            ]
            if history.get("headId") in deleted:
                history["headId"] = None
            return {"history": history}
        item = change.item.model_dump()
        existing = False
        for index, previous in enumerate(messages):
            if previous["message"]["id"] == message_id:
                existing = True
                previous_message = previous["message"]
                metadata = previous_message.get("metadata") or {}
                custom = metadata.get("custom") if isinstance(metadata, dict) else None
                if isinstance(custom, dict) and custom.get("durableTurn"):
                    incoming = item["message"]
                    status = incoming.get("status")
                    if not isinstance(status, dict) or status.get("type") != "complete":
                        return {}
                    incoming_metadata = incoming.get("metadata")
                    if not isinstance(incoming_metadata, dict):
                        incoming_metadata = incoming["metadata"] = {}
                    incoming_custom = incoming_metadata.get("custom")
                    if not isinstance(incoming_custom, dict):
                        incoming_custom = incoming_metadata["custom"] = {}
                    incoming_custom["durableTurn"] = True
                messages[index] = item
                break
        else:
            messages.append(item)
        # A late parent write must not replace the child that already became the head.
        has_child = any(saved["parentId"] == message_id for saved in messages)
        head = history.get("headId")
        if (
            change.operation == "append"
            and not has_child
            and (not existing or head in (message_id, item["parentId"]))
        ) or head is None:
            history["headId"] = message_id
        return {"history": history, "last_message_at": datetime.now(UTC)}

    return edit
