from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from pydantic import PrivateAttr

from app.config import Settings
from app.main import create_app


class RecordingModel(FakeListChatModel):
    _calls: int = PrivateAttr(default=0)

    def bind_tools(self, tools, **kwargs):
        return self

    async def _astream(self, messages, **kwargs):
        self._calls += 1
        async for chunk in super()._astream(messages, **kwargs):
            yield chunk


def test_completed_turn_replays_without_calling_model_and_survives_missing_patch():
    model = RecordingModel(responses=["first", "second"])
    client = TestClient(create_app(Settings(_env_file=None), model=model))
    thread = client.post("/api/threads", json={"id": "draft"}).json()["remoteId"]
    payload = {
        "thread_id": thread,
        "request_id": "turn-1",
        "unstable_assistantMessageId": "answer-1",
        "messages": [
            {"id": "question-1", "role": "user", "content": [{"type": "text", "text": "Hi"}]}
        ],
    }
    first = client.post("/api/chat", json=payload)
    second = client.post("/api/chat", json=payload)
    assert first.status_code == second.status_code == 200
    assert first.content == second.content
    assert model._calls == 1
    history = client.get(f"/api/threads/{thread}/history").json()
    assert [item["message"]["id"] for item in history["messages"]] == ["question-1", "answer-1"]
    assert history["messages"][-1]["message"]["content"][0]["text"] == "first"
    stale = {
        "parentId": "question-1",
        "message": {
            "id": "answer-1",
            "role": "assistant",
            "content": [{"type": "text", "text": "partial"}],
            "status": {"type": "incomplete", "reason": "error"},
        },
    }
    assert (
        client.patch(
            f"/api/threads/{thread}/history", json={"operation": "update", "item": stale}
        ).status_code
        == 204
    )
    history = client.get(f"/api/threads/{thread}/history").json()
    assert history["messages"][-1]["message"]["content"][0]["text"] == "first"


def test_duplicate_request_with_changed_payload_is_rejected():
    model = RecordingModel(responses=["first", "second"])
    client = TestClient(create_app(Settings(_env_file=None), model=model))
    thread = client.post("/api/threads", json={"id": "draft"}).json()["remoteId"]
    payload = {
        "thread_id": thread,
        "request_id": "turn-1",
        "unstable_assistantMessageId": "answer-1",
        "messages": [
            {"id": "question-1", "role": "user", "content": [{"type": "text", "text": "Hi"}]}
        ],
    }
    assert client.post("/api/chat", json=payload).status_code == 200
    payload["messages"][0]["content"][0]["text"] = "Different"
    assert client.post("/api/chat", json=payload).status_code == 409
    assert model._calls == 1


def test_failed_turn_can_retry():
    class FailingModel(RecordingModel):
        async def _astream(self, messages, **kwargs):
            self._calls += 1
            raise RuntimeError("failure")
            yield

    model = FailingModel(responses=["unused"])
    app = create_app(Settings(_env_file=None), model=model)
    client = TestClient(app)
    thread = client.post("/api/threads", json={"id": "draft"}).json()["remoteId"]
    payload = {
        "thread_id": thread,
        "unstable_assistantMessageId": "answer",
        "messages": [{"id": "question", "role": "user", "content": "Hi"}],
    }
    response = client.post("/api/chat", json=payload)
    assert response.status_code == 200
    assert "3:" in response.text
    saved = client.get(f"/api/threads/{thread}/history").json()["messages"][-1]["message"]
    assert saved["status"]["type"] == "incomplete"
    assert "interrupted" in saved["content"][0]["text"]
    assert client.post("/api/chat", json=payload).status_code == 200
    assert model._calls == 2
    assert sum(app.state.admissions.spend.values()) == 2 * app.state.admissions.reservation_units


def test_completed_turn_replays_across_postgres_app_instances():
    import os
    from pathlib import Path
    from uuid import uuid4

    import psycopg
    import pytest

    dsn = os.environ.get("TEST_DATABASE_URL")
    if not dsn:
        pytest.skip("TEST_DATABASE_URL is not set")
    with psycopg.connect(dsn) as conn:
        for path in sorted((Path(__file__).resolve().parents[1] / "migrations").glob("*.sql")):
            conn.execute(path.read_text())
        conn.execute("TRUNCATE chat_admissions, chat_spend_days, guest_session_mints")
    settings = Settings(
        _env_file=None,
        database_url=dsn,
        guest_session_secret="a" * 32,
    )
    first_model = RecordingModel(responses=["saved"])
    second_model = RecordingModel(responses=["should not run"])
    first = TestClient(create_app(settings, model=first_model))
    thread = first.post("/api/threads", json={"id": str(uuid4())}).json()["remoteId"]
    second = TestClient(create_app(settings, model=second_model), cookies=first.cookies)
    payload = {
        "thread_id": thread,
        "unstable_assistantMessageId": "answer",
        "messages": [{"id": "question", "role": "user", "content": "Hi"}],
    }
    initial = first.post("/api/chat", json=payload)
    replay = second.post("/api/chat", json=payload)
    assert initial.status_code == replay.status_code == 200
    assert replay.content == initial.content
    assert first_model._calls == 1
    assert second_model._calls == 0
    assert second.get(f"/api/threads/{thread}/history").json()["headId"] == "answer"


def test_tool_round_trip_with_same_assistant_id_is_a_new_turn():
    model = RecordingModel(responses=["first", "second"])
    client = TestClient(create_app(Settings(_env_file=None), model=model))
    thread = client.post("/api/threads", json={"id": "draft"}).json()["remoteId"]
    payload = {
        "thread_id": thread,
        "unstable_assistantMessageId": "answer",
        "messages": [{"id": "question", "role": "user", "content": "Hi"}],
    }
    assert client.post("/api/chat", json=payload).status_code == 200
    payload["messages"].append(
        {
            "id": "answer",
            "role": "assistant",
            "content": [
                {
                    "type": "tool-call",
                    "toolCallId": "t1",
                    "toolName": "web_search",
                    "args": {},
                    "result": "done",
                }
            ],
        }
    )
    assert client.post("/api/chat", json=payload).status_code == 200
    assert model._calls == 2
    content = client.get(f"/api/threads/{thread}/history").json()["messages"][-1]["message"][
        "content"
    ]
    assert content[0]["toolCallId"] == "t1"
    assert content[-1]["text"] == "second"


def test_preflight_failure_is_retryable():
    app = create_app(Settings(_env_file=None))
    client = TestClient(app)
    thread = client.post("/api/threads", json={"id": "draft"}).json()["remoteId"]
    payload = {
        "thread_id": thread,
        "request_id": "retry",
        "unstable_assistantMessageId": "answer",
        "messages": [{"id": "question", "role": "user", "content": "Hi"}],
    }
    assert client.post("/api/chat", json=payload).status_code == 503
    app.state.graph = create_app(
        Settings(_env_file=None),
        model=RecordingModel(responses=["recovered"]),
    ).state.graph
    response = client.post("/api/chat", json=payload)
    assert response.status_code == 200
    assert "recovered" in response.text.replace('"\n0:"', "")


def test_declared_short_body_cannot_bypass_limit():
    client = TestClient(
        create_app(
            Settings(_env_file=None, chat_max_request_bytes=100),
            model=RecordingModel(responses=["ok"]),
        )
    )
    response = client.post(
        "/api/chat",
        content=b" " * 101,
        headers={"content-length": "1", "content-type": "application/json"},
    )
    assert response.status_code == 413


def test_replay_does_not_reserve_spend_again():
    app = create_app(
        Settings(_env_file=None),
        model=RecordingModel(responses=["ok"]),
    )
    client = TestClient(app)
    thread = client.post("/api/threads", json={"id": "draft"}).json()["remoteId"]
    payload = {
        "thread_id": thread,
        "request_id": "same",
        "unstable_assistantMessageId": "answer",
        "messages": [{"id": "question", "role": "user", "content": "Hi"}],
    }
    assert client.post("/api/chat", json=payload).status_code == 200
    spend = dict(app.state.admissions.spend)
    assert client.post("/api/chat", json=payload).status_code == 200
    assert app.state.admissions.spend == spend


def test_terminal_marker_waits_for_successful_persistence(monkeypatch):
    import app.main as main
    from app.turns import MemoryTurns

    async def graph_with_terminal(graph, messages, controller, *args):
        controller.append_text("ok")
        controller.add_step_finish("stop")

    def fail_finish(*args):
        raise RuntimeError("storage failed")

    monkeypatch.setattr(main, "_stream_graph", graph_with_terminal)
    monkeypatch.setattr(MemoryTurns, "finish", fail_finish)
    client = TestClient(
        create_app(Settings(_env_file=None), model=RecordingModel(responses=["ok"]))
    )
    thread = client.post("/api/threads", json={"id": "draft"}).json()["remoteId"]
    payload = {
        "thread_id": thread,
        "request_id": "save-failure",
        "unstable_assistantMessageId": "answer",
        "messages": [{"id": "question", "role": "user", "content": "Hi"}],
    }
    response = client.post("/api/chat", json=payload)
    assert '0:"ok"' in response.text
    assert "\ne:" not in response.text
    assert "Could not save" in response.text


def test_oversized_stream_is_not_saved_as_completed():
    client = TestClient(
        create_app(
            Settings(_env_file=None, chat_max_stream_bytes=20),
            model=RecordingModel(responses=["abcdefghijk"]),
        )
    )
    thread = client.post("/api/threads", json={"id": "draft"}).json()["remoteId"]
    payload = {
        "thread_id": thread,
        "request_id": "large",
        "unstable_assistantMessageId": "answer",
        "messages": [{"id": "question", "role": "user", "content": "Hi"}],
    }
    assert "too large to save" in client.post("/api/chat", json=payload).text
    assert "too large to save" in client.post("/api/chat", json=payload).text


def test_rejected_turns_leave_no_rows():
    from app.admission import MemoryAdmissions

    admissions = MemoryAdmissions(1, 1, 60)
    app = create_app(
        Settings(_env_file=None),
        model=RecordingModel(responses=["ok"]),
        admissions=admissions,
    )
    client = TestClient(app)
    thread = client.post("/api/threads", json={"id": "draft"}).json()["remoteId"]
    payload = {
        "thread_id": thread,
        "request_id": "first",
        "unstable_assistantMessageId": "answer",
        "messages": [{"id": "question", "role": "user", "content": "Hi"}],
    }
    assert client.post("/api/chat", json=payload).status_code == 200
    for number in range(5):
        payload["request_id"] = f"rejected-{number}"
        assert client.post("/api/chat", json=payload).status_code == 429
    assert len(app.state.turns.rows) == 1


def test_chunked_body_is_accepted_only_within_limit():
    client = TestClient(
        create_app(
            Settings(_env_file=None, chat_max_request_bytes=128),
            model=RecordingModel(responses=["ok"]),
        )
    )
    client.get("/api/session")
    headers = {"content-type": "application/json"}
    chunks = [b'{"messages":[', b'{"role":"user","content":"Hi"}]}']
    assert client.post("/api/chat", content=iter(chunks), headers=headers).status_code == 200
    too_big = iter([b" " * 127, *chunks])
    assert client.post("/api/chat", content=too_big, headers=headers).status_code == 413


def test_rejected_spend_does_not_append_an_interrupted_reply():
    from app.admission import MemoryAdmissions

    admissions = MemoryAdmissions(5, 1, 60, reservation_units=5_000_000)
    assert admissions.admit("another", "paid").admitted
    assert admissions.reserve("another", "paid").admitted
    admissions.release("another", "paid")
    client = TestClient(
        create_app(
            Settings(_env_file=None), model=RecordingModel(responses=["no"]), admissions=admissions
        )
    )
    thread = client.post("/api/threads", json={"id": "draft"}).json()["remoteId"]
    response = client.post(
        "/api/chat",
        json={
            "thread_id": thread,
            "unstable_assistantMessageId": "unpaid",
            "messages": [{"id": "question", "role": "user", "content": "Hi"}],
        },
    )
    assert response.status_code == 429
    assert response.json()["reason"] == "spend_daily_limit"
    assert client.get(f"/api/threads/{thread}/history").json()["messages"] == []
