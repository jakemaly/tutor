"""Server-written training record: lineage, prompt context, retries and incomplete replies."""

import asyncio
import json
import os
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import psycopg
import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.attempts import (
    MemoryAttempts,
    NewAttempt,
    PostgresAttempts,
    VisibleReply,
    conversation_eligible,
    prompt_context_id,
)
from app.config import Settings
from app.documents import UploadedSource
from app.main import ChatRequest, create_app

HERE = Path(__file__).resolve().parent
FIXTURE = json.loads((HERE / "fixtures" / "training_record.json").read_text(encoding="utf-8"))
OWNER = "synthetic-guest"
TEST_DSN = os.environ.get("TEST_DATABASE_URL")
needs_postgres = pytest.mark.skipif(not TEST_DSN, reason="TEST_DATABASE_URL is not set")


class Model(FakeListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


class FakeTracer:
    """Stands in for Langfuse so recorded trace IDs can be checked."""

    def __init__(self):
        self.trace_ids: list[str] = []

    @contextmanager
    def start_as_current_observation(self, name):
        self.trace_ids.append(f"trace-{len(self.trace_ids) + 1}")
        child = SimpleNamespace(update=lambda **_: None, end=lambda: None)
        yield SimpleNamespace(
            trace_id=self.trace_ids[-1],
            update=lambda **_: None,
            start_observation=lambda **_: child,
        )

    def flush(self):
        pass


@pytest.fixture(params=["memory", pytest.param("postgres", marks=needs_postgres)])
def database_url(request):
    if request.param == "memory":
        return None
    with psycopg.connect(TEST_DSN, autocommit=True) as conn:
        for migration in sorted((HERE.parent / "migrations").glob("*.sql")):
            conn.execute(migration.read_text(encoding="utf-8"))
        conn.execute("DELETE FROM tutor_threads WHERE owner = %s", (OWNER,))
        conn.execute("DELETE FROM chat_admissions WHERE owner = %s", (OWNER,))
    return TEST_DSN


def make_app(database_url=None, responses=("ok",), sleep=None, **overrides):
    values = {
        "llm_base_url": "https://example.invalid/v1",
        "llm_model": "test-model",
        "llm_model_revision": "rev-1",
        "suggested_prompts_enabled": False,
        "database_url": database_url,
        **overrides,
    }
    return create_app(
        Settings(_env_file=None, **values), model=Model(responses=list(responses), sleep=sleep)
    )


def route(app, path, method):
    def walk(routes):
        for item in routes:
            if getattr(item, "path", None) == path and method in (item.methods or ()):
                yield item.endpoint
            included = getattr(item, "original_router", None)
            if included is not None:
                yield from walk(included.routes)

    return next(walk(app.routes))


def new_thread(app):
    body = SimpleNamespace(id=str(uuid4()))
    return route(app, "/api/threads", "POST")(body, OWNER)["remoteId"]


def user(text, message_id="question-1", source=None):
    content = [{"type": "text", "text": text}]
    if source:
        content.append({"type": "file", "data": source, "mediaType": "image/png"})
    return {"role": "user", "content": content, "unstable_id": message_id}


STUB = {"role": "assistant", "content": [], "unstable_id": "running"}


def send(app, thread, messages, attempt_id, stop_after=None, **fields):
    """Post through the real endpoint; optionally hang up once some text was streamed."""

    async def run():
        response = await route(app, "/api/chat", "POST")(
            ChatRequest(
                messages=[*messages, STUB], thread_id=thread, request_id=attempt_id, **fields
            ),
            owner=OWNER,
        )
        assert response.status_code == 200
        chunks = []
        async for chunk in response.body_iterator:
            chunks.append(chunk if isinstance(chunk, str) else bytes(chunk).decode())
            if stop_after and sum(c.count("0:") for c in chunks) >= stop_after:
                await response.body_iterator.aclose()
                break
        return "".join(chunks)

    return asyncio.run(run())


def records(app, thread):
    return app.state.attempts.list(OWNER, UUID(thread))


def test_shared_fixture_reconstructs_both_branches(database_url, monkeypatch) -> None:
    tracer = FakeTracer()
    monkeypatch.setattr("app.main.create_tracer", lambda settings: tracer)
    steps = FIXTURE["steps"]
    app = make_app(
        database_url,
        [step["reply"] for step in steps],
        sleep=0.002,
        data_use_notice_version=FIXTURE["notice_version"],
    )
    thread = new_thread(app)

    for step in steps:
        send(
            app,
            thread,
            [user(step["question"], step["parent_message_id"])],
            step["attempt_id"],
            stop_after=5 if step["status"] == "cancelled" else None,
            parentId=step["parent_message_id"],
            unstable_assistantMessageId=step["assistant_message_id"],
            regenerated_from_message_id=step.get("regenerated_from_message_id"),
        )

    rows = records(app, thread)
    assert [row["attempt_id"] for row in rows] == [step["attempt_id"] for step in steps]
    for row, step in zip(rows, steps, strict=True):
        assert row["status"] == step["status"]
        assert row["parent_message_id"] == step["parent_message_id"]
        assert row["assistant_message_id"] == step["assistant_message_id"]
        assert row["input_messages"] == [
            {
                "id": step["parent_message_id"],
                "role": "user",
                "content": [{"type": "text", "text": step["question"]}],
            }
        ]
        assert (row["model"], row["model_revision"]) == ("test-model", "rev-1")
        assert row["finished_at"] is not None
    a, b, c, d = rows
    assert [row["reply"] for row in (a, b, d)] == [steps[i]["reply"] for i in (0, 1, 3)]
    # The stopped reply keeps only what the student saw.
    assert c["reply"] and c["reply"] != steps[2]["reply"]
    assert steps[2]["reply"].startswith(c["reply"])

    assert a["prompt_context_id"] == b["prompt_context_id"] == c["prompt_context_id"]
    assert d["prompt_context_id"] != a["prompt_context_id"]
    assert [row["regenerated_from_attempt_id"] for row in rows] == [
        None,
        "attempt-a",
        "attempt-b",
        None,
    ]
    assert [row["trace_id"] for row in rows] == tracer.trace_ids
    votes = {vote["attempt_id"]: vote["rating"] for vote in FIXTURE["feedback"]}
    assert [votes.get(row["attempt_id"]) for row in rows] == ["down", "up", None, None]
    assert conversation_eligible(rows)


def test_retry_keeps_one_record_and_its_lineage(database_url) -> None:
    app = make_app(database_url, ["first", "second", "third"])
    thread = new_thread(app)
    ids = {"parentId": "question-1"}
    send(app, thread, [user("Hi")], "a", unstable_assistantMessageId="reply-a", **ids)
    send(
        app,
        thread,
        [user("Hi")],
        "b",
        unstable_assistantMessageId="lost",
        regenerated_from_message_id="reply-a",
        **ids,
    )
    send(app, thread, [user("Hi")], "b", unstable_assistantMessageId="reply-b", **ids)

    a, b = records(app, thread)
    assert (a["attempt_id"], a["tries"]) == ("a", 1)
    assert (b["attempt_id"], b["tries"], b["reply"]) == ("b", 2, "third")
    assert b["assistant_message_id"] == "reply-b"
    assert b["regenerated_from_attempt_id"] == "a"


def attempt(thread, attempt_id="a", owner=OWNER, **changes) -> NewAttempt:
    values = {
        "owner": owner,
        "attempt_id": attempt_id,
        "thread_id": thread,
        "parent_message_id": "question-1",
        "assistant_message_id": f"reply-{attempt_id}",
        "prompt_context_id": "context",
        "input_messages": [],
        "source_refs": [],
        "model": None,
        "model_revision": None,
        "prompt_revision": "prompt",
        "notice_version": None,
        "trace_id": None,
    }
    return NewAttempt(**{**values, **changes})


def test_late_finish_cannot_overwrite_the_retry(database_url) -> None:
    app = make_app(database_url)
    thread = UUID(new_thread(app))
    store = app.state.attempts
    first = store.start(attempt(thread))
    second = store.start(attempt(thread))
    store.finish(OWNER, "a", first, "completed", VisibleReply(text=["stale"]))
    assert store.list(OWNER, thread)[0]["status"] == "running"
    store.finish(OWNER, "a", second, "completed", VisibleReply(text=["fresh"]))
    assert store.list(OWNER, thread)[0]["reply"] == "fresh"


def test_regeneration_links_only_to_the_same_question_of_the_same_guest(database_url) -> None:
    app = make_app(database_url)
    thread = UUID(new_thread(app))
    store = app.state.attempts
    store.start(attempt(thread, "a"))
    store.start(attempt(thread, "edited", parent_message_id="other"), "reply-a")
    store.start(attempt(thread, "stolen", owner="another-guest"), "reply-a")
    assert store.list(OWNER, thread)[1]["regenerated_from_attempt_id"] is None
    assert store.list("another-guest", thread)[0]["regenerated_from_attempt_id"] is None


def test_deleting_a_chat_deletes_its_record(database_url) -> None:
    app = make_app(database_url)
    kept, deleted = new_thread(app), new_thread(app)
    send(app, kept, [user("Hi")], "kept")
    send(app, deleted, [user("Hi")], "deleted")

    route(app, "/api/threads/{thread}", "DELETE")(UUID(deleted), OWNER)

    assert records(app, deleted) == []
    assert len(records(app, kept)) == 1


def test_record_keeps_file_references_but_not_bytes() -> None:
    app = make_app(responses=["one", "two", "three"])
    thread = new_thread(app)
    source_id = str(uuid4())

    def upload(data):
        source = UploadedSource(source_id, "photo.png", "image/png", data, ("",))
        app.state.attachments.put(OWNER, source)

    upload(b"synthetic-image")
    message = [user("See this", source=source_id)]
    send(app, thread, message, "a")
    send(app, thread, message, "b")
    upload(b"replaced-image")
    send(app, thread, message, "c")

    a, b, c = records(app, thread)
    assert a["source_refs"][0]["id"] == source_id
    assert set(a["source_refs"][0]) == {"id", "media_type", "sha256"}
    assert "synthetic-image" not in json.dumps(a["input_messages"])
    assert a["prompt_context_id"] == b["prompt_context_id"] != c["prompt_context_id"]


def test_context_uses_original_inputs_when_compaction_summarizes() -> None:
    history = []
    for index in range(4):
        history += [
            user(f"Question {index} " + "x" * 200, f"q{index}"),
            {"role": "assistant", "content": [{"type": "text", "text": "y" * 200}]},
        ]
    history.append(user("Latest", "latest"))
    app = make_app(
        responses=["SUMMARY ONE", "reply", "SUMMARY TWO", "reply"],
        context_budget_tokens=200,
        compaction_keep_recent=3,
    )
    thread = new_thread(app)
    send(app, thread, history, "a")
    send(app, thread, history, "b")

    a, b = records(app, thread)
    assert len(a["input_messages"]) == len(history)
    assert "SUMMARY" not in json.dumps(a["input_messages"])
    assert a["prompt_context_id"] == b["prompt_context_id"]


def test_prompt_revision_changes_with_the_system_prompt() -> None:
    revisions = []
    for searxng_url in ("", "https://search.invalid"):
        app = make_app(searxng_url=searxng_url)
        thread = new_thread(app)
        send(app, thread, [user("Hi")], "a")
        revisions.append(records(app, thread)[0]["prompt_revision"])
    assert revisions[0] != revisions[1]

    thread_id = UUID(int=1)
    messages = [{"id": "q", "role": "user", "content": "Hi"}]
    assert prompt_context_id(thread_id, revisions[0], messages, []) != prompt_context_id(
        thread_id, revisions[1], messages, []
    )


def test_timeout_and_model_error_are_incomplete() -> None:
    slow = make_app(responses=["a long streamed response"], sleep=0.05, chat_max_runtime_s=0.3)
    thread = new_thread(slow)
    send(slow, thread, [user("Hi")], "a")
    row = records(slow, thread)[0]
    assert row["status"] == "timeout"
    assert row["reply"] and "a long streamed response".startswith(row["reply"])

    broken = make_app(responses=[])
    thread = new_thread(broken)
    send(broken, thread, [user("Hi")], "a")
    assert records(broken, thread)[0]["status"] == "error"


def test_storage_failure_does_not_block_the_reply() -> None:
    app = make_app(responses=["still answered"])
    thread = new_thread(app)

    def fail(*_):
        raise RuntimeError("database is down")

    app.state.attempts.start = fail
    stream = send(app, thread, [user("Hi")], "a")
    text = [json.loads(line[2:]) for line in stream.splitlines() if line.startswith("0:")]
    assert "".join(text) == "still answered"
    assert records(app, thread) == []
    assert not any(row["status"] == "active" for row in app.state.admissions.rows.values())


def test_eligibility_needs_a_notice_from_the_start_of_the_chat() -> None:
    first = {"notice_version": "v1", "input_messages": [{"role": "user"}]}
    later = {
        "notice_version": "v1",
        "input_messages": [{"role": "user"}, {"role": "assistant"}, {"role": "user"}],
    }
    assert conversation_eligible([first, later])
    assert not conversation_eligible([])
    assert not conversation_eligible([{**first, "notice_version": None}, later])
    # The start of this chat was never recorded, so it may predate the notice.
    assert not conversation_eligible([later])


def test_unconfigured_notice_is_recorded_as_missing() -> None:
    app = make_app()
    thread = new_thread(app)
    send(app, thread, [user("Hi")], "a")
    rows = records(app, thread)
    assert rows[0]["notice_version"] is None
    assert not conversation_eligible(rows)


@needs_postgres
def test_runtime_role_can_use_the_table(database_url) -> None:
    with psycopg.connect(TEST_DSN) as conn:
        for privilege in ("SELECT", "INSERT", "UPDATE", "DELETE"):
            assert conn.execute(
                "SELECT has_table_privilege('tutor_runtime', 'chat_attempts', %s)", (privilege,)
            ).fetchone()[0]


def test_stores_are_chosen_with_the_database_setting() -> None:
    assert isinstance(make_app().state.attempts, MemoryAttempts)
    assert isinstance(make_app("postgresql://u:p@127.0.0.1:1/db").state.attempts, PostgresAttempts)
