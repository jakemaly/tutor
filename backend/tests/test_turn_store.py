import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

import psycopg
import pytest
from fastapi import HTTPException

from app.threads import MemoryThreads, PostgresThreads
from app.turns import MemoryTurns, PostgresTurns


@pytest.fixture(params=["memory", "postgres"])
def stores(request):
    if request.param == "memory":
        threads = MemoryThreads()
        return threads, MemoryTurns(threads, 60)
    dsn = os.environ.get("TEST_DATABASE_URL")
    if not dsn:
        pytest.skip("TEST_DATABASE_URL is not set")
    with psycopg.connect(dsn) as conn:
        for path in sorted(
            (Path(__file__).resolve().parents[1] / "migrations").glob("00[1-5]_*.sql")
        ):
            conn.execute(path.read_text())
    return PostgresThreads(dsn), PostgresTurns(dsn, 60)


def test_concurrent_duplicate_completion_and_owner_scope(stores):
    threads, turns = stores
    owner, stranger = str(uuid4()), str(uuid4())
    thread = threads.create(owner, "draft")
    stranger_thread = threads.create(stranger, "draft")

    def begin():
        try:
            return turns.begin(owner, "turn", thread, "fingerprint")
        except HTTPException as error:
            return error.status_code

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(lambda _: begin(), range(2)))
    assert sorted(results, key=str) == [409, None]
    assert turns.begin(stranger, "turn", stranger_thread, "different") is None
    item = {"parentId": None, "message": {"id": "a", "role": "assistant", "content": []}}
    turns.prepare(owner, "turn", [item])
    turns.finish(owner, "turn", b'0:"ok"\n', [item])
    assert turns.begin(owner, "turn", thread, "fingerprint") == b'0:"ok"\n'
    with pytest.raises(HTTPException) as mismatch:
        turns.begin(owner, "turn", thread, "different")
    assert mismatch.value.status_code == 409
    assert threads.get(owner, thread)["history"]["messages"] == [item]
    turns.interrupt(stranger, "turn")
    assert turns.begin(stranger, "turn", stranger_thread, "different") is None


def test_finishing_old_branch_does_not_move_new_head(stores):
    from app.threads import HistoryChange, HistoryItem, history_edit

    threads, turns = stores
    owner = str(uuid4())
    thread = threads.create(owner, "draft")
    assert turns.begin(owner, "turn", thread, "fingerprint") is None
    answer = {
        "parentId": "question",
        "message": {"id": "answer", "role": "assistant", "content": []},
    }
    turns.prepare(owner, "turn", [answer])
    other = {"parentId": None, "message": {"id": "other", "role": "user", "content": []}}
    threads.change(
        owner, thread, history_edit(HistoryChange(operation="append", item=HistoryItem(**other)))
    )
    turns.finish(owner, "turn", b"reply", [answer])
    assert threads.get(owner, thread)["history"]["headId"] == "other"


def test_expired_attempt_cannot_mutate_replacement(stores):
    threads, turns = stores
    owner = str(uuid4())
    thread = threads.create(owner, "draft")
    turns.lease_s = -1
    turns.begin(owner, "turn", thread, "fingerprint", "old")
    turns.lease_s = 60
    turns.begin(owner, "turn", thread, "fingerprint", "new")
    item = {"parentId": None, "message": {"id": "answer", "role": "assistant", "content": []}}
    with pytest.raises(RuntimeError):
        turns.prepare(owner, "turn", [item], "old")
    with pytest.raises(RuntimeError):
        turns.finish(owner, "turn", b"old", [item], "old")
    turns.interrupt(owner, "turn", "old", True)
    turns.prepare(owner, "turn", [item], "new")
    turns.finish(owner, "turn", b"new", [item], "new")
    assert turns.begin(owner, "turn", thread, "fingerprint", "next") == b"new"


def test_delayed_prepare_preserves_newer_head(stores):
    from app.threads import HistoryChange, HistoryItem, history_edit

    threads, turns = stores
    owner = str(uuid4())
    thread = threads.create(owner, "draft")
    turns.begin(owner, "turn", thread, "fingerprint", "attempt")
    newer = {"parentId": None, "message": {"id": "newer", "role": "user", "content": []}}
    threads.change(
        owner, thread, history_edit(HistoryChange(operation="append", item=HistoryItem(**newer)))
    )
    old = {"parentId": None, "message": {"id": "old", "role": "assistant", "content": []}}
    turns.prepare(owner, "turn", [old], "attempt")
    assert threads.get(owner, thread)["history"]["headId"] == "newer"


def test_deleting_memory_thread_removes_saved_stream():
    threads = MemoryThreads()
    turns = MemoryTurns(threads, 60)
    thread = threads.create("owner", "draft")
    turns.begin("owner", "turn", thread, "fingerprint", "attempt")
    turns.finish("owner", "turn", b"stream", [], "attempt")
    threads.delete("owner", thread)
    assert turns.rows == {}


def test_rejected_attempt_deletes_turn(stores):
    threads, turns = stores
    owner = str(uuid4())
    thread = threads.create(owner, "draft")
    for number in range(5):
        turns.begin(owner, str(number), thread, "fingerprint", "attempt")
        turns.interrupt(owner, str(number), "attempt", True)
    if isinstance(turns, MemoryTurns):
        assert not turns.rows
    else:
        with turns.connect() as conn:
            assert (
                conn.execute(
                    "SELECT count(*) AS n FROM chat_turns WHERE owner = %s", (owner,)
                ).fetchone()["n"]
                == 0
            )
