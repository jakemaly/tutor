from fastapi.testclient import TestClient

from app.admission import MemoryAdmissions
from app.config import Settings
from app.main import create_app


def test_learning_evidence_is_private_idempotent_and_recoverable():
    app = create_app(Settings(_env_file=None))
    learner = TestClient(app)
    initial = learner.get("/api/learning").json()
    item = initial["recommendation"]["item"]
    assert "answer" not in item
    attempt = {"id": "attempt-1", "item_id": item["id"], "answer": "4"}
    result = learner.post("/api/learning/attempts", json=attempt)
    assert result.status_code == 200
    assert result.json()["correct"] is True
    assert result.json()["first_unaided"] is True
    assert learner.post("/api/learning/attempts", json=attempt).json() == result.json()
    assert (
        learner.post("/api/learning/attempts", json={**attempt, "answer": "5"}).status_code == 409
    )
    reopened = TestClient(app, cookies=learner.cookies)
    assert len(reopened.get("/api/learning").json()["history"]) == 1
    assert TestClient(app).get("/api/learning").json()["history"] == []
    assert learner.delete("/api/learning").status_code == 204
    assert reopened.get("/api/learning").json()["history"] == []


def test_help_and_skip_are_distinct_from_first_unaided():
    learner = TestClient(create_app(Settings(_env_file=None)))
    item = learner.get("/api/learning").json()["recommendation"]["item"]["id"]
    assert learner.post("/api/learning/help", json={"id": "a", "item_id": item}).status_code == 200
    assisted = learner.post(
        "/api/learning/attempts", json={"id": "a", "item_id": item, "answer": "4"}
    ).json()
    assert assisted["assisted"] is True
    assert assisted["first_unaided"] is False
    skipped = learner.post(
        "/api/learning/attempts", json={"id": "b", "item_id": item, "skip": True}
    ).json()
    assert skipped["correct"] is None
    assert skipped["first_unaided"] is False


def test_recommendation_and_chat_context_are_based_on_saved_evidence():
    from app.learning import MemoryLearning, chat_learning_context

    store = MemoryLearning()
    assert chat_learning_context(store, "owner") is None
    app = create_app(Settings(_env_file=None))
    learner = TestClient(app)
    item = learner.get("/api/learning").json()["recommendation"]["item"]["id"]
    learner.post("/api/learning/attempts", json={"id": "first", "item_id": item, "answer": "9"})
    snapshot = learner.get("/api/learning").json()
    assert snapshot["history"][0]["correct"] is False
    assert snapshot["recommendation"]["item"]["id"] != item


def test_postgres_store_persists_and_isolates_when_configured():
    import os
    from pathlib import Path
    from uuid import uuid4

    import psycopg
    import pytest

    from app.learning import PostgresLearning

    dsn = os.environ.get("TEST_DATABASE_URL")
    if not dsn:
        pytest.skip("TEST_DATABASE_URL is not set")
    with psycopg.connect(dsn) as conn:
        conn.execute(
            "DO $$ BEGIN IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'tutor_runtime') "
            "THEN CREATE ROLE tutor_runtime NOLOGIN; END IF; END $$"
        )
        conn.execute((Path(__file__).parents[1] / "migrations/007_learning.sql").read_text())
    owner = str(uuid4())
    store = PostgresLearning(dsn)
    try:
        store.change(owner, lambda state: state["attempts"].update({"a": {"item_id": "linear-1"}}))
        assert (
            PostgresLearning(dsn).change(owner, lambda state: state["attempts"]["a"]["item_id"])
            == "linear-1"
        )
        assert store.change(owner + "other", lambda state: state["attempts"]) == {}
    finally:
        store.delete(owner)
        store.delete(owner + "other")


def test_postgres_routes_serialize_duplicate_submissions():
    import os
    from concurrent.futures import ThreadPoolExecutor

    import pytest
    from fastapi import FastAPI

    from app.guest import GuestSessions
    from app.learning import PostgresLearning, learning_routes

    dsn = os.environ.get("TEST_DATABASE_URL")
    if not dsn:
        pytest.skip("TEST_DATABASE_URL is not set")
    app = FastAPI()
    app.state.guests = GuestSessions(b"x" * 32, 3600)
    app.state.admissions = MemoryAdmissions(250, 20, 60)
    app.include_router(learning_routes(PostgresLearning(dsn)))
    learner = TestClient(app)
    learner.get("/api/learning")
    cookies = dict(learner.cookies)
    payload = {"id": "same", "item_id": "linear-1", "answer": "4"}

    def submit(_):
        return TestClient(app, cookies=cookies).post("/api/learning/attempts", json=payload).json()

    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(submit, range(4)))
        assert all(result == results[0] for result in results)
        assert len(learner.get("/api/learning").json()["history"]) == 1
        assert TestClient(app).get("/api/learning").json()["history"] == []
    finally:
        learner.delete("/api/learning")


def test_help_survives_reload_before_submission():
    app = create_app(Settings(_env_file=None))
    learner = TestClient(app)
    item = learner.get("/api/learning").json()["recommendation"]["item"]["id"]
    learner.post("/api/learning/help", json={"id": "before-reload", "item_id": item})
    reopened = TestClient(app, cookies=learner.cookies)
    result = reopened.post(
        "/api/learning/attempts",
        json={"id": "after-reload", "item_id": item, "answer": "4"},
    ).json()
    assert result["assisted"] is True
    assert result["first_unaided"] is False


def test_multi_instance_without_database_does_not_pretend_to_save(monkeypatch):
    monkeypatch.setenv("VERCEL", "1")
    learner = TestClient(create_app(Settings(_env_file=None)))
    assert learner.get("/api/learning").status_code == 503


def test_chat_receives_only_its_owners_bounded_practice_context():
    from test_chat import RecordingFakeChatModel, configured_settings, guest_client, user_message

    model = RecordingFakeChatModel(responses=["A hint."])
    app = create_app(configured_settings(), model=model)
    learner = guest_client(app)
    learner.post(
        "/api/learning/attempts", json={"id": "first", "item_id": "linear-1", "answer": "4"}
    )
    assert (
        learner.post("/api/chat", json={"messages": [user_message("Help me")]}).status_code == 200
    )
    assert any(
        "1 recent recorded attempts" in str(message.content) for message in model._seen_messages[-1]
    )
    stranger = guest_client(app)
    assert stranger.post("/api/chat", json={"messages": [user_message("Hello")]}).status_code == 200
    assert all(
        "1 recent recorded attempts" not in str(message.content)
        for message in model._seen_messages[-1]
    )


def test_small_set_completes_and_offers_fresh_targeted_variants():
    learner = TestClient(create_app(Settings(_env_file=None)))
    for item, answer, skip, help_used in [
        ("linear-1", "4", False, False),
        ("linear-2", "7", False, True),
        ("linear-3", "", True, False),
    ]:
        if help_used:
            learner.post("/api/learning/help", json={"id": item, "item_id": item})
        response = learner.post(
            "/api/learning/attempts",
            json={"id": item, "item_id": item, "answer": answer, "skip": skip},
        )
        assert response.status_code == 200
    snapshot = learner.get("/api/learning").json()
    assert snapshot["recommendation"] is None
    choices = snapshot["choices"]
    assert [choice["item"]["id"] for choice in choices] == ["linear-2-variant", "linear-3-variant"]
    for choice, answer in zip(choices, ["6", "5"], strict=True):
        item = choice["item"]
        result = learner.post(
            "/api/learning/attempts",
            json={"id": item["id"], "item_id": item["id"], "answer": answer},
        ).json()
        assert result["correct"] is True
        assert result["first_unaided"] is True
    assert learner.get("/api/learning").json()["choices"] == []


def test_fresh_variants_have_independent_keys_and_correct_unaided_needs_no_drill():
    learner = TestClient(create_app(Settings(_env_file=None)))
    for item, answer in [("linear-1", "4"), ("linear-2", "7"), ("linear-3", "3")]:
        result = learner.post(
            "/api/learning/attempts", json={"id": item, "item_id": item, "answer": answer}
        ).json()
        assert result["correct"] and result["first_unaided"]
    snapshot = learner.get("/api/learning").json()
    assert snapshot["recommendation"] is None
    assert snapshot["choices"] == []
    for item, answer in [
        ("linear-1-variant", "6"),
        ("linear-2-variant", "6"),
        ("linear-3-variant", "5"),
    ]:
        result = learner.post(
            "/api/learning/attempts", json={"id": item, "item_id": item, "answer": answer}
        ).json()
        assert result["correct"] and result["first_unaided"]


def test_reads_and_chat_do_not_create_or_mutate_state():
    from fastapi import FastAPI

    from app.guest import GuestSessions
    from app.learning import MemoryLearning, chat_learning_context, learning_routes

    store = MemoryLearning()
    app = FastAPI()
    app.state.guests = GuestSessions(b"x" * 32, 3600)
    app.state.admissions = MemoryAdmissions(250, 20, 60)
    app.include_router(learning_routes(store))
    assert TestClient(app).get("/api/learning").status_code == 200
    assert chat_learning_context(store, "unknown") is None
    assert store.rows == {}


def test_rolling_history_remains_usable_and_preserves_first_attempt(monkeypatch):
    import app.learning as learning

    monkeypatch.setattr(learning, "HISTORY_LIMIT", 2)
    client = TestClient(create_app(Settings(_env_file=None)))
    for attempt, item in [
        ("a", "linear-1"),
        ("b", "linear-2"),
        ("c", "linear-3"),
        ("d", "linear-1"),
    ]:
        result = client.post(
            "/api/learning/attempts", json={"id": attempt, "item_id": item, "answer": "4"}
        )
        assert result.status_code == 200
    assert result.json()["first_unaided"] is False
    assert [row["id"] for row in client.get("/api/learning").json()["history"]] == ["c", "d"]


def test_postgres_chat_context_reads_only_summary(monkeypatch):
    from app.learning import PostgresLearning

    class Connection:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def execute(self, query, params):
            assert query == "SELECT context FROM learning_state WHERE owner = %s"
            assert params == ("owner",)
            return self

        def fetchone(self):
            return {"context": "Learning practice: 1 recent recorded attempts."}

    monkeypatch.setattr("app.learning.psycopg.connect", lambda *args, **kwargs: Connection())
    assert "1 recent recorded attempts" in PostgresLearning("unused").chat_context("owner")


def test_postgres_context_is_shared_updated_and_deleted():
    import os
    from pathlib import Path
    from uuid import uuid4

    import psycopg
    import pytest

    from app.learning import PostgresLearning

    dsn = os.environ.get("TEST_DATABASE_URL")
    if not dsn:
        pytest.skip("TEST_DATABASE_URL is not set")
    with psycopg.connect(dsn) as conn:
        conn.execute(
            "DO $$ BEGIN IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'tutor_runtime') "
            "THEN CREATE ROLE tutor_runtime NOLOGIN; END IF; END $$"
        )
        conn.execute((Path(__file__).parents[1] / "migrations/007_learning.sql").read_text())
    owner = str(uuid4())
    other = str(uuid4())
    first = PostgresLearning(dsn)
    second = PostgresLearning(dsn)

    def record(state, attempt):
        state["attempts"][attempt] = {"result": {"id": attempt}}

    try:
        assert second.chat_context(owner) is None
        first.change(owner, lambda state: record(state, "a"))
        context = second.chat_context(owner)
        assert "1 recent recorded attempts" in context
        assert "Solve" not in context
        assert len(context) < 256
        assert second.chat_context(other) is None
        second.change(owner, lambda state: record(state, "b"))
        assert "2 recent recorded attempts" in first.chat_context(owner)
        first.delete(owner)
        assert second.chat_context(owner) is None
        assert first.chat_context(owner) is None
        second.change(other, lambda state: record(state, "c"))
        assert first.chat_context(owner) is None
        assert "1 recent recorded attempts" in first.chat_context(other)
    finally:
        first.delete(owner)
        first.delete(other)


def test_postgres_read_and_chat_leave_learning_state_unchanged():
    import os
    from uuid import uuid4

    import psycopg
    import pytest

    from app.learning import PostgresLearning, chat_learning_context

    dsn = os.environ.get("TEST_DATABASE_URL")
    if not dsn:
        pytest.skip("TEST_DATABASE_URL is not set")
    owner = str(uuid4())
    store = PostgresLearning(dsn)
    try:
        assert store.read(owner, lambda state: state["attempts"]) == {}
        assert chat_learning_context(store, owner) is None
        with psycopg.connect(dsn) as conn:
            assert (
                conn.execute("SELECT 1 FROM learning_state WHERE owner = %s", (owner,)).fetchone()
                is None
            )
        store.change(owner, lambda state: state["attempts"].update({"a": {"item_id": "linear-1"}}))
        with psycopg.connect(dsn) as conn:
            before = conn.execute(
                "SELECT xmin::text FROM learning_state WHERE owner = %s FOR UPDATE", (owner,)
            ).fetchone()
            assert store.read(owner, lambda state: state["attempts"]["a"]["item_id"]) == "linear-1"
            assert chat_learning_context(store, owner) is None
        with psycopg.connect(dsn) as conn:
            assert (
                conn.execute(
                    "SELECT xmin::text FROM learning_state WHERE owner = %s", (owner,)
                ).fetchone()
                == before
            )
    finally:
        store.delete(owner)


def test_algebra_grading_accepts_assignment_and_exact_rational_forms():
    from app.learning import same_value

    for answer in ("x = 4", "X=4.0", "x = 8 / 2", "+4"):
        assert same_value(answer, "4")
    for answer in ("x = 4.01", "x = 4 / 0", "2x = 4", "x = 4 or 5"):
        assert not same_value(answer, "4")


def test_context_separates_independent_success_from_hints_without_answers():
    from app.learning import practice_context

    results = [
        {"first_unaided": True, "correct": True, "answer": "private"},
        {"first_unaided": True, "correct": False},
        {"assisted": True, "correct": True},
        {"skipped": True},
    ]
    summary = practice_context({"attempts": {i: {"result": r} for i, r in enumerate(results)}})
    assert "1/2 correct on first unaided attempts" in summary
    assert "1 with help" in summary
    assert "private" not in summary
    assert len(summary) < 256
