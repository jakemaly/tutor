import asyncio
import json
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk
from test_admission import RecordingModel

from app.admission import MemoryAdmissions
from app.config import Settings
from app.main import create_app
from app.turns import MemoryTurns


def settings(**overrides):
    return Settings(_env_file=None, suggested_prompts_enabled=False, **overrides)


def start(app):
    client = TestClient(app)
    thread = client.post("/api/threads", json={"id": str(uuid4())}).json()["remoteId"]
    question = {"id": "question", "role": "user", "content": [{"type": "text", "text": "Hi"}]}
    return client, {
        "thread_id": thread,
        "unstable_assistantMessageId": "answer",
        "messages": [question],
        "history_user": {"parentId": None, "message": question},
    }


def saved_reply(client, payload):
    history = client.get(f"/api/threads/{payload['thread_id']}/history").json()
    assert [item["message"]["id"] for item in history["messages"]] == ["question", "answer"]
    assert history["headId"] == "answer"
    return history["messages"][-1]["message"]


def write_from_browser(client, payload, text, status):
    message = {
        "id": "answer",
        "role": "assistant",
        "content": [{"type": "text", "text": text}],
        "status": {"type": status},
    }
    item = {"parentId": "question", "message": message}
    response = client.patch(
        f"/api/threads/{payload['thread_id']}/history", json={"operation": "append", "item": item}
    )
    assert response.status_code == 204


def test_completed_turn_replays_without_model_or_allowance_and_ignores_stale_writes():
    model = RecordingModel(responses=["first", "second"])
    app = create_app(settings(), model=model)
    client, payload = start(app)
    first = client.post("/api/chat", json=payload)
    admissions = {key: row.copy() for key, row in app.state.admissions.rows.items()}
    second = client.post("/api/chat", json=payload)
    assert first.status_code == second.status_code == 200
    assert first.content == second.content
    assert model._calls == 1
    assert app.state.admissions.rows == admissions
    write_from_browser(client, payload, "first", "complete")
    write_from_browser(client, payload, "partial", "incomplete")
    assert saved_reply(client, payload)["content"][0]["text"] == "first"


def test_failed_turn_can_retry():
    class FailingModel(RecordingModel):
        async def _astream(self, messages, **kwargs):
            self._calls += 1
            raise RuntimeError("failure")
            yield

    model = FailingModel(responses=["unused"])
    client, payload = start(create_app(settings(), model=model))
    assert "3:" in client.post("/api/chat", json=payload).text
    saved = saved_reply(client, payload)
    assert saved["status"]["type"] == "incomplete"
    assert "interrupted" in saved["content"][0]["text"]
    write_from_browser(client, payload, "partial", "incomplete")
    assert saved_reply(client, payload)["content"][0]["text"] == "partial"
    assert client.post("/api/chat", json=payload).status_code == 200
    assert model._calls == 2


def test_stop_during_a_write_frees_the_slot_and_the_turn():
    class StallingModel(RecordingModel):
        async def _astream(self, messages, **kwargs):
            for word in "Let us work it out step by step".split():
                yield ChatGenerationChunk(message=AIMessageChunk(content=word + " "))
            await asyncio.sleep(3600)

    app = create_app(settings(), model=StallingModel(responses=["unused"]))
    client, payload = start(app)
    cookie = f"tutor_guest={client.cookies['tutor_guest']}"

    async def stop():
        gone = asyncio.Event()
        sent = []

        async def receive():
            if not sent:
                sent.append(True)
                return {"type": "http.request", "body": json.dumps(payload).encode()}
            await gone.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            if message.get("body"):
                gone.set()
                await asyncio.sleep(0.05)

        headers = [(b"content-type", b"application/json"), (b"cookie", cookie.encode())]
        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/chat",
            "raw_path": b"/api/chat",
            "query_string": b"",
            "root_path": "",
            "headers": headers,
            "client": ("127.0.0.1", 1),
            "server": ("127.0.0.1", 80),
        }
        await asyncio.wait_for(app(scope, receive, send), 5)
        await asyncio.sleep(0.2)
        (admission,) = app.state.admissions.rows.values()
        (thread,) = app.state.threads.rows.values()
        (turn,) = thread["turns"].values()
        return admission["status"], turn["status"]

    assert asyncio.run(stop()) == ("finished", "interrupted")


def test_stalled_suggestions_do_not_lose_the_reply(monkeypatch):
    async def stall(*args):
        await asyncio.sleep(5)

    monkeypatch.setattr("app.main.suggest_next_prompts", stall)
    app = create_app(
        Settings(_env_file=None, chat_idle_timeout_s=0.2, chat_max_runtime_s=1),
        model=RecordingModel(responses=["answer"]),
    )
    client, payload = start(app)
    assert "3:" not in client.post("/api/chat", json=payload).text
    saved = saved_reply(client, payload)
    assert saved["content"][0]["text"] == "answer"
    assert saved["status"]["type"] == "complete"


def test_completed_turn_replays_across_postgres_app_instances(database):
    shared = settings(database_url=database, guest_session_secret="a" * 32)
    first_model = RecordingModel(responses=["saved"])
    second_model = RecordingModel(responses=["should not run"])
    first, payload = start(create_app(shared, model=first_model))
    del payload["history_user"]
    second = TestClient(create_app(shared, model=second_model), cookies=first.cookies)
    initial = first.post("/api/chat", json=payload)
    replay = second.post("/api/chat", json=payload)
    assert initial.status_code == replay.status_code == 200
    assert replay.content == initial.content
    assert (first_model._calls, second_model._calls) == (1, 0)
    assert saved_reply(second, payload)["content"][0]["text"] == "saved"


def test_preflight_failure_is_retryable():
    app = create_app(settings())
    client, payload = start(app)
    assert client.post("/api/chat", json=payload).status_code == 503
    model = RecordingModel(responses=["recovered"])
    app.state.graph = create_app(settings(), model=model).state.graph
    assert client.post("/api/chat", json=payload).status_code == 200
    assert model._calls == 1


@pytest.mark.parametrize(
    ("limits", "save_fails", "notice"),
    [({}, True, "Could not save"), ({"chat_max_stream_bytes": 20}, False, "too large to save")],
)
def test_unsaved_reply_says_so_and_does_not_replay(monkeypatch, limits, save_fails, notice):
    save = MemoryTurns.save

    def fail(self, *args):
        if len(args) == 6:
            raise RuntimeError("storage failed")
        save(self, *args)

    if save_fails:
        monkeypatch.setattr(MemoryTurns, "save", fail)
    model = RecordingModel(responses=["abcdefghijk"])
    client, payload = start(create_app(settings(**limits), model=model))
    for _ in range(2):
        assert notice in client.post("/api/chat", json=payload).text
    assert model._calls == 2


def test_rejected_turns_leave_no_rows():
    app = create_app(
        settings(), model=RecordingModel(responses=["ok"]), admissions=MemoryAdmissions(1, 1, 60)
    )
    client, payload = start(app)
    assert client.post("/api/chat", json=payload).status_code == 200
    payload["unstable_assistantMessageId"] = "another"
    assert client.post("/api/chat", json=payload).status_code == 429
    (thread,) = app.state.threads.rows.values()
    assert len(thread["turns"]) == 1


def test_declared_short_body_cannot_bypass_limit():
    app = create_app(settings(chat_max_request_bytes=100), model=RecordingModel(responses=["ok"]))
    headers = {"content-length": "1", "content-type": "application/json"}
    response = TestClient(app).post("/api/chat", content=b" " * 101, headers=headers)
    assert response.status_code == 413


def test_chunked_body_is_accepted_only_within_limit():
    app = create_app(settings(chat_max_request_bytes=128), model=RecordingModel(responses=["ok"]))
    client = TestClient(app)
    client.get("/api/session")
    headers = {"content-type": "application/json"}
    chunks = [b'{"messages":[', b'{"role":"user","content":"Hi"}]}']
    assert client.post("/api/chat", content=iter(chunks), headers=headers).status_code == 200
    too_big = iter([b" " * 127, *chunks])
    assert client.post("/api/chat", content=too_big, headers=headers).status_code == 413
