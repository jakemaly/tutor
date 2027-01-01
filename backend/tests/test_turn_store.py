import threading
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from uuid import uuid4

import pytest
from fastapi import HTTPException

from app.threads import HistoryChange, HistoryItem, MemoryThreads, PostgresThreads, history_edit
from app.turns import MemoryTurns, PostgresTurns


@pytest.fixture(params=["memory", "postgres"])
def stores(request):
    if request.param == "memory":
        threads = MemoryThreads()
        return threads, MemoryTurns(threads, 60)
    threads = PostgresThreads(request.getfixturevalue("database"))
    return threads, PostgresTurns(threads, 60)


def message(message_id, role="assistant"):
    return {"parentId": None, "message": {"id": message_id, "role": role, "content": []}}


def test_concurrent_duplicate_completion_and_owner_scope(stores):
    threads, turns = stores
    owner, stranger = str(uuid4()), str(uuid4())
    thread = threads.create(owner, "draft")
    stranger_thread = threads.create(stranger, "draft")

    def begin(attempt):
        try:
            turns.begin(owner, "turn", thread, attempt)
            return attempt
        except HTTPException as error:
            return error.status_code

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = sorted(executor.map(begin, ["a", "b"]), key=str)
    assert results[0] == 409
    assert turns.begin(stranger, "turn", stranger_thread, "s") is None
    turns.save(owner, "turn", thread, results[1], [message("answer")])
    turns.save(owner, "turn", thread, results[1], [message("answer")], b"reply")
    assert turns.begin(owner, "turn", thread, "next") == b"reply"
    assert threads.get(owner, thread)["history"]["messages"] == [message("answer")]
    turns.interrupt(stranger, "turn", stranger_thread, "s")
    assert turns.begin(stranger, "turn", stranger_thread, "t") is None


def test_finishing_old_branch_does_not_move_new_head(stores):
    threads, turns = stores
    owner = str(uuid4())
    thread = threads.create(owner, "draft")
    turns.begin(owner, "turn", thread, "attempt")
    newer = HistoryChange(operation="append", item=HistoryItem(**message("newer", "user")))
    threads.change(owner, thread, history_edit(newer))
    turns.save(owner, "turn", thread, "attempt", [message("answer")])
    turns.save(owner, "turn", thread, "attempt", [message("answer")], b"reply")
    assert threads.get(owner, thread)["history"]["headId"] == "newer"


@pytest.mark.parametrize("question_saved_first", [True, False])
def test_follow_up_reply_becomes_head(stores, question_saved_first):
    threads, turns = stores
    owner = str(uuid4())
    thread = threads.create(owner, "draft")

    def append(item):
        change = HistoryChange(operation="append", item=HistoryItem(**item))
        threads.change(owner, thread, history_edit(change))

    append(message("earlier"))
    turns.begin(owner, "turn", thread, "attempt")
    items = [message("question", "user"), message("answer")]
    if question_saved_first:
        append(items[0])
    turns.save(owner, "turn", thread, "attempt", items)
    turns.save(owner, "turn", thread, "attempt", items, b"reply")
    assert threads.get(owner, thread)["history"]["headId"] == "answer"


def test_expired_attempt_cannot_mutate_replacement(stores):
    threads, turns = stores
    owner = str(uuid4())
    thread = threads.create(owner, "draft")
    turns.lease_s = -1
    turns.begin(owner, "turn", thread, "old")
    turns.lease_s = 60
    turns.begin(owner, "turn", thread, "new")
    with pytest.raises(RuntimeError):
        turns.save(owner, "turn", thread, "old", [message("answer")], b"old")
    turns.interrupt(owner, "turn", thread, "old", delete=True)
    turns.save(owner, "turn", thread, "new", [message("answer")], b"new")
    assert turns.begin(owner, "turn", thread, "next") == b"new"


def test_rejected_attempt_can_begin_again_with_a_clean_turn(stores):
    threads, turns = stores
    owner = str(uuid4())
    thread = threads.create(owner, "draft")
    turns.begin(owner, "turn", thread, "rejected")
    turns.interrupt(owner, "turn", thread, "rejected", delete=True)
    if isinstance(turns, MemoryTurns):
        assert threads.get(owner, thread)["turns"] == {}
    else:
        with threads.connect() as conn:
            assert turns._turn(conn, owner, "turn") is None
    assert turns.begin(owner, "turn", thread, "next") is None


def test_overlapping_sends_saves_and_deletes_do_not_deadlock(database):
    threads = PostgresThreads(database)
    turns = PostgresTurns(threads, 60)

    def race(*calls):
        barrier = threading.Barrier(len(calls))

        def run(call):
            barrier.wait()
            try:
                call()
            except HTTPException as error:
                assert error.status_code == 404

        with ThreadPoolExecutor(len(calls)) as executor:
            list(executor.map(run, calls))

    for _ in range(20):
        owner = str(uuid4())
        thread = threads.create(owner, "draft")
        race(*(partial(turns.begin, owner, turn, thread, "attempt") for turn in ("a", "b")))
        race(
            partial(turns.save, owner, "a", thread, "attempt", [message("answer")], b"reply"),
            partial(threads.delete, owner, thread),
        )
